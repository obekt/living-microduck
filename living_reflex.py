"""ChoCho Living Robot v2 — Always-On Reflexes, Mood/Grudge Engine, Live Eye Contact & 60 FPS Tracking.

Runs underneath the LLM brain so ChoCho feels ALIVE like Wall-E / Anki Vector:
  - Live Eye Contact: smoothly tracks people's faces/bodies with robot.head()
  - Hardware Reflexes (<100ms):
      * Picked Up -> protests aloud + flaps beak + red LED + annoyance++ (grudge!)
      * Knocked Over -> recovers upright + defiant roast + annoyance++
      * Hand in front of beak (ToF < 15cm) -> leans back startled + yellow blink + inquire quack
  - Mood & Drives: energy, boredom, annoyance (grudge), trust -> injected into Gemma 4 E4B
  - Continuous Real-Time Follow-Me (duckling mode!) using 58 FPS YOLOWorld
  - Fast 5-8s Visual-Servoing Hunt & Kick / Pick-Up using real YOLOWorld bounding boxes + ToF + odom
"""

from __future__ import annotations

import base64
import json
import logging
import math
import random
import threading
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from chocho import ChoCho
from chocho_audio import ChoChoSpeaker
from geometry3d import SightingsMemory, project_box_to_floor
from vision_tracker import Detection, VisionTracker, expand_target_aliases

logger = logging.getLogger("living_reflex")

PICKUP_PROTESTS = [
    "Hey! Put me down, I have tiny legs!",
    "Excuse me! Unhand the duck immediately!",
    "Whoa! No picking up the merchandise!",
    "Put me back on the floor right now!",
]

PUTDOWN_LINES = [
    "Thank you. Do not touch the merchandise again.",
    "Finally! My dignity is barely intact.",
    "Rude. I am remembering that.",
]

FALL_RECOVER_LINES = [
    "Rude! Watch me get right back up!",
    "Nice try! You cannot keep this duck down!",
    "Hey! Gravity is my enemy, not yours!",
]


class MoodState:
    """Persistent emotional drives that make ChoCho feel like it has real memory & attitude."""

    def __init__(self):
        self.energy: float = 85.0     # 0..100
        self.boredom: float = 15.0    # 0..100
        self.annoyance: float = 0.0   # 0..100 (grudge!)
        self.trust: float = 75.0      # 0..100
        self.last_event: str = "woke up fresh"
        self._last_tick = time.monotonic()

    def tick(self, someone_present: bool) -> None:
        now = time.monotonic()
        dt = max(0.0, min(5.0, now - self._last_tick))
        self._last_tick = now
        # Boredom rises gently over several minutes; annoyance cools down gently over ~90s
        self.boredom = min(100.0, self.boredom + (0.15 if someone_present else 0.30) * dt)
        self.annoyance = max(0.0, self.annoyance - 0.8 * dt)
        self.energy = max(15.0, min(100.0, self.energy + 0.15 * dt))

    def on_user_interaction(self, text: str) -> None:
        self.boredom = max(0.0, self.boredom - 35.0)
        low = text.lower()
        if any(w in low for w in ("sorry", "apologize", "good duck", "good boy", "cute", "love you", "celebrate", "awesome", "nice")):
            self.annoyance = max(0.0, self.annoyance - 45.0)
            self.trust = min(100.0, self.trust + 12.0)
            self.energy = min(100.0, self.energy + 10.0)
            self.last_event = "human was nice / apologized"
        elif any(w in low for w in ("bad duck", "stupid", "shut up", "useless")):
            self.annoyance = min(100.0, self.annoyance + 30.0)
            self.trust = max(0.0, self.trust - 10.0)
            self.last_event = "human insulted me"

    def on_picked_up(self) -> None:
        self.annoyance = min(100.0, self.annoyance + 35.0)
        self.boredom = 0.0
        self.last_event = "human picked me up without asking!"

    def on_fallen(self) -> None:
        self.annoyance = min(100.0, self.annoyance + 45.0)
        self.boredom = 0.0
        self.last_event = "got knocked over and had to stand back up!"

    def on_action_success(self, label: str) -> None:
        self.boredom = max(0.0, self.boredom - 25.0)
        self.energy = max(10.0, self.energy - 3.0)
        self.last_event = f"pulled off {label}"

    @property
    def label(self) -> str:
        if self.annoyance >= 50:
            return "grumpy_grudge"
        if self.annoyance >= 25:
            return "annoyed"
        if self.boredom >= 75:
            return "bored"
        if self.energy >= 80 and self.trust >= 75:
            return "playful"
        return "curious"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mood": self.label,
            "energy": round(self.energy),
            "boredom": round(self.boredom),
            "annoyance": round(self.annoyance),
            "trust": round(self.trust),
            "last_event": self.last_event,
        }

    def prompt_context(self) -> str:
        d = self.to_dict()
        extra = ""
        if self.annoyance >= 40:
            extra = " You currently hold a playful GRUDGE because of what just happened—be extra sassy until the human apologizes or compliments you!"
        elif self.boredom >= 75:
            extra = " You feel bored and restless—act eager for attention or mischief!"
        return (
            f"Mood={d['mood']} (energy={d['energy']}%, boredom={d['boredom']}%, "
            f"grudge/annoyance={d['annoyance']}%, recent='{d['last_event']}').{extra}"
        )


class LivingReflexEngine:
    """Background 8 Hz living body-language, reflex, eye-contact, and 58 FPS YOLO tracking engine."""

    def __init__(
        self,
        duck: ChoCho,
        speaker: ChoChoSpeaker,
        tracker: VisionTracker,
        mood: MoodState,
        is_brain_busy: Callable[[], bool],
        memory: Optional[SightingsMemory] = None,
        on_trigger_brain: Optional[Callable[[str, str], None]] = None,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ):
        self.duck = duck
        self.speaker = speaker
        self.tracker = tracker
        self.mood = mood
        self.is_brain_busy = is_brain_busy
        self.memory = memory
        self.on_trigger_brain = on_trigger_brain
        self.on_event = on_event

        # Feature switches (all controllable live from Studio UI)
        self.reflexes_enabled = True
        self.eye_contact_enabled = True
        self.auto_think_enabled = True
        self.free_will_roam = False
        self.follow_mode = False
        self.phone_police_active = False
        self.suppress_tts = False  # Suppresses Kokoro reflex voice when MiniCPM-o native voice is active

        # Internal state
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._prev_picked_up = False
        self._prev_fallen = False
        self._last_startle_ts = 0.0
        self._last_roam_ts = 0.0
        self._phone_seen_since = 0.0
        self._last_phone_roast_ts = 0.0
        self._rule_seen_since: dict[str, float] = {}
        self._rule_last_fired: dict[str, float] = {}
        self._seen_labels_last_ts: dict[str, float] = {}
        self._new_obj_since: dict[str, float] = {}
        self._last_auto_think_ts = 0.0
        self._last_curiosity_ts = time.monotonic()
        self._last_human_ts = 0.0
        self._scene_bg: Optional[np.ndarray] = None
        self._scene_change_since = 0.0
        self._prev_head_vec: Optional[tuple[float, ...]] = None
        self._prev_odom_xy: tuple[float, float] = (0.0, 0.0)
        self._last_glance_ts = 0.0
        self._idle_yaw = 0.0
        self._idle_pitch = -0.10
        self._smooth_yaw = 0.0
        self._smooth_pitch = -0.12
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_frame_lock = threading.Lock()
        self._vlm_http = httpx.Client(timeout=12.0)
        self._follow_lost_frames = 0
        self._follow_cmd: list[float] = [0.0, 0.0, 0.0]
        self._follow_hb_stop = threading.Event()
        self._follow_hb_thread: Optional[threading.Thread] = None
        self._hearing_perk_until = 0.0
        self.active_behavior = "standby"

    def _emit(self, ev: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        # Pre-load any persisted watch-rule target classes into YOLOWorld-s
        if self.memory:
            extra: list[str] = []
            for r in self.memory.list_rules():
                extra.extend(expand_target_aliases(str(r.get("target", ""))))
            if extra:
                self.tracker.ensure_classes(extra)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def note_human_activity(self) -> None:
        """Reset autonomous timers & scene baseline after human dialogue/actions so ChoCho doesn't jump in 3s later."""
        now = time.monotonic()
        self._last_human_ts = now
        self._last_auto_think_ts = now
        self._last_curiosity_ts = now
        self._scene_bg = None
        self._scene_change_since = 0.0

    def sync_watch_rule_classes(self) -> None:
        if not self.memory:
            return
        extra: list[str] = []
        for r in self.memory.list_rules():
            extra.extend(expand_target_aliases(str(r.get("target", ""))))
        if extra:
            self.tracker.ensure_classes(extra)

    def stop(self) -> None:
        self.set_follow_mode(False)
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_annotated_jpeg(self, quality: int = 80) -> Optional[bytes]:
        """Return latest camera frame with live YOLOWorld 3D HUD boxes + projected ToF depth dots."""
        with self._latest_frame_lock:
            frame = None if self._latest_frame_bgr is None else self._latest_frame_bgr.copy()
        if frame is None:
            return None
        tof_dots = self.duck.tof.camera_dots() if self.tracker.show_tof_dots else None
        annotated = self.tracker.annotate_bgr(frame, tof_dots=tof_dots)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def on_hearing_start(self) -> None:
        """<100ms Wall-E attention perk the exact millisecond human speech begins (silent, zero mic interference!)."""
        if self.duck.fallen or self.is_brain_busy():
            return
        self._hearing_perk_until = time.monotonic() + 1.8
        self.active_behavior = "listening_perk"
        # Aim curiously toward visible human with cute Wall-E head tilt + soft cyan glow
        people = [d for d in self.tracker.latest_detections if d.label == "person"]
        yaw = self._smooth_yaw
        if people:
            p = max(people, key=lambda d: d.h_norm * d.conf)
            yaw = max(-0.55, min(0.55, (0.5 - p.x_norm) * 0.9))
        tilt = random.choice([0.26, -0.26])
        try:
            self.duck.flashlight(True, color="cyan", brightness=0.55)
            for _ in range(3):
                self.duck.head(-0.04, -0.20, yaw, tilt, alpha=0.55)
                time.sleep(0.025)
        except Exception:
            pass

    def _follow_heartbeat(self) -> None:
        while not self._follow_hb_stop.is_set():
            if self.follow_mode and not self.is_brain_busy() and not self.duck.fallen and self.duck.policy == "walk":
                vx, vy, vyaw = self._follow_cmd
                self.duck.stream_rpc.notify("robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw})
            time.sleep(0.045)

    def set_follow_mode(self, enabled: bool) -> None:
        self.follow_mode = bool(enabled)
        self._follow_lost_frames = 0
        self._follow_cmd = [0.0, 0.0, 0.0]
        self.tracker.locked_target = "person" if self.follow_mode else None
        if self.follow_mode:
            if self._follow_hb_thread is None or not self._follow_hb_thread.is_alive():
                self._follow_hb_stop.clear()
                self._follow_hb_thread = threading.Thread(target=self._follow_heartbeat, daemon=True)
                self._follow_hb_thread.start()
        else:
            self._follow_hb_stop.set()
            self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        self._emit({"type": "status", "status": "follow_on" if self.follow_mode else "follow_off"})

    def _run(self) -> None:
        logger.info("LivingReflexEngine started")
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._tick()
            except Exception as e:
                logger.debug("Reflex tick skipped (ChoCho offline?): %s", e)
                self.active_behavior = "offline"
                self._stop.wait(1.0)
                continue
            elapsed = time.monotonic() - t0
            wait_s = max(0.02, 0.13 - elapsed)  # ~7-8 Hz living loop
            self._stop.wait(wait_s)

    def _enrich_3d(self, dets: list[Detection]) -> None:
        """Compute exact gravity-leveled floor-plane (ahead_m, left_m) for every detection!"""
        st = self.duck.latest_state
        if not st:
            return
        vid = self.duck._get_video_info()
        th = self.duck.trunk_height_m
        for d in dets:
            pt = project_box_to_floor(st, vid, d.x_norm, d.bottom_y_norm, trunk_height_m=th)
            if pt is not None:
                d.ahead_m, d.left_m = pt

    def _tick(self) -> None:
        # 1. Grab live camera frame (30 FPS zero-copy WebRTC or SSH HTTP) + YOLOWorld + 3D floor projection!
        try:
            img_bgr = self.duck.grab_frame_bgr(max_width=640)
            dets = self.tracker.detect_bgr(img_bgr, conf=0.26, imgsz=640)
            self._enrich_3d(dets)
            if self.memory:
                for d in dets[:5]:
                    self.memory.record_sighting(d.label, d.ahead_m, d.left_m, d.conf)
            with self._latest_frame_lock:
                self._latest_frame_bgr = img_bgr
        except Exception:
            self.active_behavior = "offline"
            return

        now = time.monotonic()
        people = [d for d in dets if d.label == "person"]
        phones = [d for d in dets if d.label == "cell phone" and d.conf >= 0.35]
        self.mood.tick(someone_present=bool(people))

        # 2. Instant Hardware Reflexes (Picked Up, Knocked Over, Hand-in-Beak)
        if self.reflexes_enabled:
            picked = self.duck.picked_up
            if picked and not self._prev_picked_up:
                self._prev_picked_up = True
                self.follow_mode = False
                self.mood.on_picked_up()
                self.active_behavior = "reflex:picked_up"
                threading.Thread(target=self._reflex_picked_up, daemon=True).start()
                return
            elif not picked and self._prev_picked_up:
                self._prev_picked_up = False
                self.active_behavior = "reflex:put_down"
                threading.Thread(target=self._reflex_put_down, daemon=True).start()
                return

            fallen = self.duck.fallen
            if fallen and not self._prev_fallen:
                self._prev_fallen = True
                self.follow_mode = False
                self.mood.on_fallen()
                self.active_behavior = "reflex:fallen"
                self.duck.flashlight(True, color="red", brightness=1.0)
                self._emit({"type": "reflex", "name": "fallen", "text": "Whoa! I tipped over! Put me back on my feet!"})
                threading.Thread(target=self._reflex_fallen_cry, daemon=True).start()
                return
            elif not fallen and self._prev_fallen:
                self._prev_fallen = False
                threading.Thread(target=self._reflex_recovered, daemon=True).start()
                return
            elif fallen:
                self.active_behavior = "fallen_waiting"
                return

        # Yield body control cleanly whenever the LLM brain / speaker is actively using ChoCho
        if self.is_brain_busy() or self.speaker.is_speaking:
            self.active_behavior = "yielding_to_brain"
            return

        # 3. Continuous Real-Time Duckling Follow-Me Mode!
        if self.follow_mode and self.duck.allow_walking:
            self._tick_follow_me(people)
            return

        # 4. Instant Hand-In-Face Startle Reflex (ToF < 15 cm suddenly while idle)
        c_cm = self.duck.tof.center_cm
        if self.reflexes_enabled and c_cm is not None and c_cm < 15 and (now - self._last_startle_ts) > 5.0:
            self._last_startle_ts = now
            self.active_behavior = "reflex:startle"
            threading.Thread(target=self._reflex_startle, daemon=True).start()
            return

        # 5. Instant Phone-Police Vision Trigger (zero waiting for slow watchdog timer!)
        if self.phone_police_active and phones:
            if self._phone_seen_since == 0.0:
                self._phone_seen_since = now
            elif (now - self._phone_seen_since) >= 1.1 and (now - self._last_phone_roast_ts) > 10.0:
                self._last_phone_roast_ts = now
                self._phone_seen_since = 0.0
                if self.on_trigger_brain:
                    self._emit({"type": "reflex", "name": "phone_detected", "text": "Caught you on your phone!"})
                    threading.Thread(
                        target=self.on_trigger_brain,
                        args=("[PHONE DETECTED IN HAND BY VISION] Catch them scrolling and scold them right now!", "phone_reflex"),
                        daemon=True,
                    ).start()
                return
        else:
            self._phone_seen_since = 0.0

        # 5b. Instant Voice-Taught Watch Rules ("IF you see X -> DO Y", zero LLM polling overhead!)
        if self.memory and self.on_trigger_brain and (now - self._last_human_ts) >= 2.5:
            rules = self.memory.list_rules()
            if rules:
                for rule in rules:
                    tgt = str(rule.get("target") or "")
                    rxn = str(rule.get("reaction") or "approach")
                    if not tgt:
                        continue
                    aliases = expand_target_aliases(tgt)
                    matches = [d for d in dets if d.label in aliases and d.conf >= 0.28]
                    if matches:
                        if tgt not in self._rule_seen_since:
                            self._rule_seen_since[tgt] = now
                        elif (
                            (now - self._rule_seen_since[tgt]) >= 0.55
                            and (now - self._rule_last_fired.get(tgt, 0.0)) >= 14.0
                        ):
                            self._rule_last_fired[tgt] = now
                            self._last_auto_think_ts = now
                            self._rule_seen_since.pop(tgt, None)
                            best = max(matches, key=lambda d: d.conf)
                            pos_str = (
                                f"{best.ahead_m*100:.0f}cm ahead"
                                if best.ahead_m is not None
                                else ("left" if best.x_norm < 0.36 else ("right" if best.x_norm > 0.64 else "center"))
                            )
                            if rule.get("once"):
                                self.memory.remove_rule(tgt)
                            self.active_behavior = f"rule:{tgt}->{rxn}"
                            self._emit({"type": "reflex", "name": "watch_rule", "text": f"Rule triggered: {tgt} -> {rxn}!"})
                            prompt = (
                                f"[AUTONOMOUS WATCH RULE TRIGGERED] You just spotted '{tgt}' ({pos_str}) on camera! "
                                f"Earlier the human taught you: IF you see '{tgt}' -> {rxn}. "
                                f"React excitedly like Wall-E and execute that exact action RIGHT NOW!"
                            )
                            threading.Thread(
                                target=self.on_trigger_brain,
                                args=(prompt, "autonomous_rule"),
                                daemon=True,
                            ).start()
                            return
                    else:
                        self._rule_seen_since.pop(tgt, None)

        # 5c. Autonomous Proactive "Auto-Think" Mind: wakes Gemma 4 on genuinely NEW objects or scene changes!
        if (
            self.auto_think_enabled
            and self.on_trigger_brain
            and now >= self._hearing_perk_until
            and (now - self._last_auto_think_ts) >= 11.0
            and (now - self._last_human_ts) >= 6.0
        ):
            # Signal A: A newly appeared YOLO object (not seen in the last 14s, steady for >=0.75s)
            present_now = {d.label for d in dets if d.conf >= 0.34}
            for lbl in list(self._new_obj_since.keys()):
                if lbl not in present_now:
                    self._new_obj_since.pop(lbl, None)

            triggered_new: Optional[Detection] = None
            for d in dets:
                if d.conf < 0.34:
                    continue
                last_seen = self._seen_labels_last_ts.get(d.label, 0.0)
                gap_need = 22.0 if d.label == "person" else 14.0
                if (now - last_seen) >= gap_need:
                    if d.label not in self._new_obj_since:
                        self._new_obj_since[d.label] = now
                    elif (now - self._new_obj_since[d.label]) >= 0.75:
                        triggered_new = d
                        break

            for d in dets:
                if d.conf >= 0.30:
                    self._seen_labels_last_ts[d.label] = now

            if triggered_new is not None:
                self._new_obj_since.pop(triggered_new.label, None)
                self._last_auto_think_ts = now
                self._scene_bg = None
                pos_str = (
                    f"{triggered_new.ahead_m*100:.0f}cm ahead"
                    if triggered_new.ahead_m is not None
                    else ("left" if triggered_new.x_norm < 0.36 else ("right" if triggered_new.x_norm > 0.64 else "center"))
                )
                self.active_behavior = f"auto_think:{triggered_new.label}"
                self._emit({"type": "reflex", "name": "auto_think", "text": f"Noticed new {triggered_new.label} ({pos_str})"})
                prompt = (
                    f"[AUTONOMOUS OBSERVATION] A new '{triggered_new.label}' just appeared in front of you ({pos_str}). "
                    f"Nobody spoke yet — you noticed it with your own eyes! "
                    f"Check your Active Taught Rules and Saved Notes from what the human told you earlier: "
                    f"if it matches a rule (like 'if you see X, kick it'), DO IT NOW! "
                    f"Otherwise react naturally like a curious living pet (comment excitedly, investigate, or ask the human 'Ooh, what is that? Can I kick it?'). "
                    f"If you already reacted to this exact object or nothing is interesting, return empty say='' and actions=[]."
                )
                threading.Thread(
                    target=self.on_trigger_brain,
                    args=(prompt, "autonomous_mind"),
                    daemon=True,
                ).start()
                return

            # Signal B: Visual scene-change wake-up (spots arbitrary custom objects/boxes held up in front of ChoCho!)
            st = self.duck.latest_state or {}
            head_raw = st.get("head")
            head_vec = tuple(round(float(x), 3) for x in head_raw) if isinstance(head_raw, (list, tuple)) and len(head_raw) == 4 else None
            head_steady = (
                head_vec is not None
                and self._prev_head_vec is not None
                and max(abs(a - b) for a, b in zip(head_vec, self._prev_head_vec)) < 0.045
            )
            odom_moved = math.hypot(self.duck.odom_xy[0] - self._prev_odom_xy[0], self.duck.odom_xy[1] - self._prev_odom_xy[1])
            self._prev_head_vec = head_vec
            self._prev_odom_xy = self.duck.odom_xy

            h_im, w_im = img_bgr.shape[:2]
            crop = img_bgr[int(h_im * 0.22):int(h_im * 0.96), int(w_im * 0.14):int(w_im * 0.86)]
            gray = cv2.cvtColor(cv2.resize(crop, (120, 68)), cv2.COLOR_BGR2GRAY)
            thumb = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

            if not head_steady or odom_moved > 0.015 or self._scene_bg is None:
                self._scene_bg = thumb
                self._scene_change_since = 0.0
            else:
                diff = float(np.mean(np.abs(thumb - self._scene_bg)))
                if diff >= 24.0:
                    if self._scene_change_since == 0.0:
                        self._scene_change_since = now
                    elif (now - self._scene_change_since) >= 1.0:
                        self._scene_bg = thumb
                        self._scene_change_since = 0.0
                        self._last_auto_think_ts = now + 10.0  # 22s total cooldown between scene-change remarks
                        self.active_behavior = "auto_think:scene_change"
                        self._emit({"type": "reflex", "name": "auto_think", "text": "Something new appeared in front of me!"})
                        prompt = (
                            "[AUTONOMOUS OBSERVATION] Something new was just placed or shown right in front of you without anyone speaking! "
                            "Look carefully at the camera image, check your Active Taught Rules and Saved Notes from what the human told you earlier: "
                            "if it matches what they asked you to do when you see it, DO IT NOW! "
                            "Otherwise react like a curious living pet — comment on what you see or ask the human ('Ooh, what is that?!', 'Is that for me?'). "
                            "If it is just lighting/shadow or an empty unchanged room, stay completely quiet (say='', actions=[])."
                        )
                        threading.Thread(
                            target=self.on_trigger_brain,
                            args=(prompt, "autonomous_mind"),
                            daemon=True,
                        ).start()
                        return
                else:
                    self._scene_bg = 0.90 * self._scene_bg + 0.10 * thumb
                    self._scene_change_since = 0.0

            # Signal C: Periodic Own-Brain Curiosity Pulse (every ~35s while idle so ChoCho stays alive without nagging!)
            if (now - self._last_curiosity_ts) >= 35.0 and (now - self._last_auto_think_ts) >= 25.0:
                self._last_curiosity_ts = now
                self._last_auto_think_ts = now
                self.active_behavior = "auto_think:curiosity"
                prompt = (
                    "[AUTONOMOUS OWN-BRAIN CHECK] You are quietly looking around the room on your own. "
                    "Look closely at the camera image right now and check your Active Taught Rules & Saved Notes: "
                    "1) If you see an object matching ANY Active Taught Rule or Saved Note from the human, react and DO IT NOW! "
                    "2) If a human is holding a BRAND NEW object right up to your face, ask curiously about it! "
                    "3) If it is just the same room, walls, furniture, or your human just standing nearby with nothing new, stay COMPLETELY SILENT (say='', actions=[]) — do NOT repeat 'person there' or start unrequested pick_up/walks!"
                )
                threading.Thread(
                    target=self.on_trigger_brain,
                    args=(prompt, "autonomous_mind"),
                    daemon=True,
                ).start()
                return
        else:
            # Keep seen_labels fresh while busy/cooling down so existing room objects don't trigger as "new"
            for d in dets:
                if d.conf >= 0.30:
                    self._seen_labels_last_ts[d.label] = now

        # 6. Live Eye Contact + Expressive Wall-E Idle Breathing/Glances
        # Respect explicit look commands ("look left", "look up", Click-to-Look) AND beak grip hold!
        if (
            self.eye_contact_enabled
            and now >= self._hearing_perk_until
            and now >= self.duck.head_hold_until
            and not self.duck.beak_grip.holds
        ):
            if people:
                target = max(people, key=lambda d: d.h_norm * d.conf)
                err_x = 0.5 - target.x_norm
                face_y = max(0.05, target.y_norm - 0.25 * target.h_norm)
                err_y = face_y - 0.45
                desired_yaw = max(-0.62, min(0.62, self._smooth_yaw + err_x * 0.45))
                desired_pitch = max(-0.42, min(0.28, -0.14 + err_y * 0.55))
                self._smooth_yaw = 0.72 * self._smooth_yaw + 0.28 * desired_yaw
                self._smooth_pitch = 0.72 * self._smooth_pitch + 0.28 * desired_pitch
                # Subtle organic Wall-E puppy curiosity tilt while maintaining eye contact!
                curious_roll = 0.14 * math.sin(now * 0.75)
                self.duck.head(0.0, self._smooth_pitch, self._smooth_yaw, curious_roll, alpha=0.25)
                self.active_behavior = "eye_contact"
            else:
                if (now - self._last_glance_ts) > random.uniform(2.6, 4.8):
                    self._last_glance_ts = now
                    self._idle_yaw = random.uniform(-0.48, 0.48)
                    self._idle_pitch = random.uniform(-0.22, 0.24)
                breath = 0.03 * math.sin(now * 2.2)
                idle_roll = 0.12 * math.sin(now * 0.9)
                self._smooth_yaw = 0.82 * self._smooth_yaw + 0.18 * self._idle_yaw
                self._smooth_pitch = 0.82 * self._smooth_pitch + 0.18 * (self._idle_pitch + breath)
                self.duck.head(0.0, self._smooth_pitch, self._smooth_yaw, idle_roll, alpha=0.20)
                self.active_behavior = "living_idle"

        # 7. Free-Will Autonomous Roam when bored (Floor Mode only)
        if (
            self.free_will_roam
            and self.duck.allow_walking
            and self.duck.policy == "walk"
            and self.mood.boredom >= 65.0
            and (now - self._last_roam_ts) > 12.0
        ):
            self._last_roam_ts = now
            self.mood.boredom = max(15.0, self.mood.boredom - 40.0)
            self.active_behavior = "free_will_roam"
            threading.Thread(target=self._free_will_stroll, daemon=True).start()

    def _speak_reflex(self, line: str) -> None:
        if not self.suppress_tts:
            self.speaker.speak(line)

    # ---- Hardware Reflex Handlers ----

    def _reflex_picked_up(self) -> None:
        line = random.choice(PICKUP_PROTESTS)
        self._emit({"type": "reflex", "name": "picked_up", "text": line})
        try:
            self.duck.flashlight(True, color="red", brightness=1.0)
            self.duck.sound("alarm")
            if self.suppress_tts and self.on_trigger_brain:
                self.on_trigger_brain("Someone just picked you up into the air! Protest playfully!", "body_sensor")
            else:
                self._speak_reflex(line)
        except Exception as e:
            logger.debug("picked_up reflex err: %s", e)

    def _reflex_put_down(self) -> None:
        line = random.choice(PUTDOWN_LINES)
        self._emit({"type": "reflex", "name": "put_down", "text": line})
        try:
            self.duck.flashlight(False, color="red")
            self.duck.do("defiant", wait_s=1.0)
            if self.suppress_tts and self.on_trigger_brain:
                self.on_trigger_brain("You were just put back down on the floor.", "body_sensor")
            else:
                self._speak_reflex(line)
        except Exception as e:
            logger.debug("put_down reflex err: %s", e)

    def _reflex_fallen_cry(self) -> None:
        try:
            self.duck.sound("alarm")
            self._speak_reflex("Whoa, I tipped over! Stand me back on my feet!")
        except Exception as e:
            logger.debug("fallen_cry err: %s", e)

    def _reflex_recovered(self) -> None:
        line = random.choice(FALL_RECOVER_LINES)
        self._emit({"type": "reflex", "name": "recovered", "text": line})
        try:
            time.sleep(0.8)
            self.duck.flashlight(False, color="red")
            self.duck.do("defiant", wait_s=1.0)
            self._speak_reflex(line)
        except Exception as e:
            logger.debug("recovered reflex err: %s", e)

    def _reflex_startle(self) -> None:
        self._emit({"type": "reflex", "name": "startle", "text": "Whoa! Hand in my face!"})
        try:
            self.duck.flashlight(True, color="yellow", brightness=0.8)
            self.duck.sound("inquire")
            self.duck.pose(z=-0.015, roll=0.0, pitch=-0.12, active=True)
            self.duck.head(-0.1, -0.25, 0.0, 0.25, alpha=0.5)
            time.sleep(0.75)
        except Exception as e:
            logger.debug("startle reflex err: %s", e)
        finally:
            self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
            self.duck.flashlight(False, color="yellow")

    def _free_will_stroll(self) -> None:
        try:
            tof = self.duck.tof.summary()
            c = tof.get("center_cm") or 100
            l = tof.get("left_cm") or 100
            r = tof.get("right_cm") or 100
            if c < 45:
                deg = 85.0 if l >= r else -85.0
                self.duck.turn_degrees(deg)
            else:
                self.duck.sound("chirp")
                self.duck.move_sync(vx=0.20, vy=0.0, vyaw=random.uniform(-0.35, 0.35), duration_s=1.1, obstacle_stop_cm=30)
        except Exception as e:
            logger.debug("free_will_stroll err: %s", e)

    # ---- Continuous Smooth 20 Hz Follow-Me (interruptible anytime by voice!) ----

    def _tick_follow_me(self, people: list[Detection]) -> None:
        if self.duck.policy != "walk":
            self._follow_cmd = [0.0, 0.0, 0.0]
            self.duck.ensure_standing()
            return
        self.duck.head(0.0, -0.22, 0.0, 0.08 * math.sin(time.monotonic() * 2.5), alpha=0.35)

        if not people:
            self._follow_lost_frames += 1
            if self._follow_lost_frames <= 14:
                self._follow_cmd = [0.0, 0.0, -1.40]
                self.active_behavior = "follow:searching"
            else:
                self._follow_cmd = [0.0, 0.0, 0.0]
                self.active_behavior = "follow:waiting"
            return

        self._follow_lost_frames = 0
        person = max(people, key=lambda d: d.h_norm * d.conf)
        err = 0.5 - person.x_norm
        c_cm = self.duck.tof.center_cm

        if (c_cm is not None and c_cm < 55) or person.h_norm > 0.78:
            vyaw = 2.05 if err > 0.14 else (-1.55 if err < -0.14 else 0.0)
            self._follow_cmd = [0.0, 0.0, vyaw]
            self.active_behavior = "follow:arrived"
            return

        if abs(err) > 0.26:
            self._follow_cmd = [0.0, 0.0, 2.05 if err > 0 else -1.60]
        else:
            vyaw = max(-1.55, min(2.05, err * (6.2 if err > 0 else 4.2)))
            self._follow_cmd = [0.27, 0.0, vyaw]
        self.active_behavior = f"follow:chasing(x={person.x_norm:.2f})"

    # ---- Choreographed Wall-E / Pixar Viral Stunts ----

    def run_stunt(self, stunt: str, abort_evt: threading.Event) -> dict[str, Any]:
        """Multi-beat expressive Wall-E performances (interruptible cleanly via abort_evt!)."""
        s = stunt.lower().strip()
        self.active_behavior = f"stunt:{s}"
        try:
            if s == "dance":
                colors = ["cyan", "magenta", "yellow", "green"]
                self.duck.sound("wheee")
                for beat in range(8):
                    if abort_evt.is_set() or self.duck.fallen:
                        break
                    self.duck.flashlight(True, color=colors[beat % len(colors)], brightness=0.95)
                    sign = 1.0 if beat % 2 == 0 else -1.0
                    self.duck.pose(z=-0.014 if beat % 2 == 0 else 0.0, roll=0.14 * sign, pitch=-0.06 * sign, active=True)
                    self.duck.head(0.06 if beat % 2 == 0 else -0.04, -0.18 if beat % 2 == 0 else 0.12, 0.42 * sign, 0.30 * sign, alpha=0.55)
                    self.duck.mouth(0.75 if beat % 2 == 0 else 0.15)
                    if self.duck.allow_walking and self.duck.policy == "walk" and beat in (2, 5):
                        self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 1.65 * sign})
                    else:
                        self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
                    time.sleep(0.32)
                self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
                self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
                self.duck.mouth(0.0)
                if not abort_evt.is_set() and not self.duck.fallen:
                    self.duck.do("excited", wait_s=1.0)
                    self.duck.sound("chirp")
                self.duck.flashlight(False, color="green")
                self.mood.on_action_success("dance")
                return {"ok": True, "stunt": "dance"}

            if s == "tantrum":
                self.duck.flashlight(True, color="red", brightness=1.0)
                self.duck.sound("alarm")
                if not abort_evt.is_set():
                    self.duck.do("angry", wait_s=0.9)
                if self.duck.allow_walking and self.duck.policy == "walk" and not abort_evt.is_set():
                    self.duck.turn_degrees(135.0)
                if not abort_evt.is_set():
                    self.duck.do("defiant", wait_s=0.8)
                    # Cheeky grumpy peek back over the shoulder!
                    for _ in range(4):
                        self.duck.head(0.0, -0.10, -0.58, -0.18, alpha=0.45)
                        time.sleep(0.04)
                    time.sleep(0.7)
                self.duck.flashlight(False, color="red")
                self.mood.annoyance = min(100.0, self.mood.annoyance + 20.0)
                return {"ok": True, "stunt": "tantrum"}

            if s in ("peekaboo", "shy"):
                self.duck.flashlight(True, color="blue", brightness=0.7)
                self.duck.pose(z=-0.025, roll=0.0, pitch=0.14, active=True)
                for yaw, roll in [(0.45, 0.25), (-0.45, -0.25), (0.0, 0.0)]:
                    if abort_evt.is_set():
                        break
                    for _ in range(4):
                        self.duck.head(0.12, 0.10, yaw, roll, alpha=0.35)
                        time.sleep(0.05)
                    time.sleep(0.35)
                self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
                if not abort_evt.is_set():
                    self.duck.sound("coo")
                    self.duck.do("curious", wait_s=0.9)
                self.duck.flashlight(False, color="blue")
                self.mood.on_action_success("peekaboo")
                return {"ok": True, "stunt": "peekaboo"}

            if s == "celebrate":
                self.duck.flashlight(True, color="yellow", brightness=1.0)
                self.duck.sound("wheee")
                if self.duck.allow_walking and self.duck.policy == "walk" and not abort_evt.is_set():
                    self.duck.turn_degrees(180.0)
                    self.duck.flashlight(True, color="green", brightness=1.0)
                    if not abort_evt.is_set():
                        self.duck.turn_degrees(-180.0)
                if not abort_evt.is_set():
                    self.duck.do("excited", wait_s=1.0)
                    self.duck.do("laugh", wait_s=0.9)
                self.duck.flashlight(False, color="green")
                self.mood.on_action_success("celebrate")
                return {"ok": True, "stunt": "celebrate"}

            if s == "investigate":
                self.duck.flashlight(True, color="white", brightness=0.85)
                self.duck.sound("inquire")
                if self.duck.allow_walking and self.duck.policy == "walk" and not abort_evt.is_set():
                    self.duck.move_sync(vx=0.26, vy=0.0, vyaw=0.0, duration_s=0.95, obstacle_stop_cm=22)
                if not abort_evt.is_set():
                    self.duck.pose(z=-0.01, roll=0.0, pitch=0.14, active=True)
                    for yaw, roll in [(0.22, 0.28), (-0.22, -0.28)]:
                        if abort_evt.is_set():
                            break
                        for _ in range(4):
                            self.duck.head(0.14, 0.16, yaw, roll, alpha=0.4)
                            time.sleep(0.04)
                        time.sleep(0.35)
                    self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
                    self.duck.do("curious", wait_s=0.8)
                self.duck.flashlight(False, color="white")
                self.mood.on_action_success("investigate")
                return {"ok": True, "stunt": "investigate"}

            return {"ok": False, "error": f"unknown stunt {stunt}"}
        finally:
            self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
            self.duck.head(0.0, -0.10, 0.0, 0.0, alpha=0.35)
            self.active_behavior = "living_idle"

    # ---- Gemma 4 E4B VLM Grounding Fallback (spots ANY arbitrary object YOLOWorld misses!) ----

    def _vlm_locate_on_floor(self, img_bgr: np.ndarray, target: str) -> Optional[Detection]:
        """Ask local Gemma 4 E4B (~0.7s) to locate an arbitrary floor object when YOLOWorld-s misses it."""
        schema = {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "x_center_pct": {"type": "integer"},
                "bottom_y_pct": {"type": "integer"},
            },
            "required": ["found", "x_center_pct", "bottom_y_pct"],
            "additionalProperties": False,
        }
        try:
            small = cv2.resize(img_bgr, (480, 270)) if img_bgr.shape[1] > 480 else img_bgr
            ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if not ok:
                return None
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            t0 = time.monotonic()
            r = self._vlm_http.post(
                "http://127.0.0.1:18080/v1/chat/completions",
                json={
                    "model": "gemma-4-e4b",
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "floor_loc", "strict": True, "schema": schema},
                    },
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {
                                "type": "text",
                                "text": (
                                    f"Is there a '{target}' clearly sitting on the floor in this photo "
                                    f"(ignore walls, cabinets, chairs, sofas, or objects on tables/shelves)? "
                                    f"If yes, set found=true and estimate where its bottom touches the floor as percentages 0..100: "
                                    f"x_center_pct (0=far left, 50=center, 100=far right) and bottom_y_pct (0=top, 100=bottom). "
                                    f"If not clearly on the floor, set found=false."
                                ),
                            },
                        ],
                    }],
                    "temperature": 0.0,
                    "max_tokens": 50,
                    "id_slot": 1,
                    "cache_prompt": True,
                },
            )
            r.raise_for_status()
            out = json.loads(r.json()["choices"][0]["message"]["content"])
            dt_ms = (time.monotonic() - t0) * 1000
            logger.info("Gemma4 VLM Floor-Locate %r (%.0fms): %s", target, dt_ms, out)
            if not out.get("found"):
                return None
            xn = max(0.05, min(0.95, float(out.get("x_center_pct", 50)) / 100.0))
            by = max(0.35, min(0.99, float(out.get("bottom_y_pct", 75)) / 100.0))
            h, w = img_bgr.shape[:2]
            cx, cy_b = int(xn * w), int(by * h)
            det = Detection(
                label=f"vlm:{target}",
                conf=0.80,
                x_norm=xn,
                y_norm=max(0.1, by - 0.10),
                w_norm=0.14,
                h_norm=0.18,
                bottom_y_norm=by,
                xyxy=(max(0, cx - 35), max(0, cy_b - 55), min(w - 1, cx + 35), cy_b),
            )
            self._enrich_3d([det])
            return det
        except Exception as e:
            logger.debug("VLM floor locate error: %s", e)
            return None

    def _vlm_approach_and_act(
        self,
        target: str,
        action: str,
        first_det: Detection,
        abort_evt: threading.Event,
    ) -> dict[str, Any]:
        """Gemma-4 VLM + Hardware ToF + Odometry closed-loop approach for objects YOLOWorld-s can't detect!"""
        self.duck.flashlight(True, color="cyan", brightness=0.85)
        self.duck.sound("inquire")
        det: Optional[Detection] = first_det
        locked_foot_y = 0.055 if (det.x_norm <= 0.50) else -0.055
        last_x = det.x_norm
        last_dist_m: Optional[float] = None
        arrived = False

        for step in range(8):
            if abort_evt.is_set() or self.duck.fallen or self.duck.picked_up:
                return {"ok": False, "aborted": True}
            if det is None:
                try:
                    img = self.duck.grab_frame_bgr(max_width=640)
                    det = self._vlm_locate_on_floor(img, target)
                except Exception:
                    det = None
                if det is None:
                    for _ in range(5):
                        self.duck.head(0.32, 0.45, 0.0, 0.0, alpha=0.55)
                        time.sleep(0.03)
                    time.sleep(0.35)
                    try:
                        img = self.duck.grab_frame_bgr(max_width=640)
                        det = self._vlm_locate_on_floor(img, target)
                    except Exception:
                        det = None
                if det is None:
                    c_cm = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
                    # If previous step was already <= 45cm and we just stepped forward into it, it slipped right under our toes!
                    if step >= 1 and ((last_dist_m is not None and last_dist_m <= 0.45) or (c_cm is not None and c_cm <= 28)):
                        logger.info("VLM target slipped right under toes (prev_dist=%s ToF=%s) -> ARRIVED!", last_dist_m, c_cm)
                        arrived = True
                        break
                    break

            last_x = det.x_norm
            c_cm = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
            dist_pre = (c_cm / 100.0) if (c_cm is not None and 10 <= c_cm <= 160) else det.ahead_m
            err_deg = (0.50 - det.x_norm) * 60.0

            # If already within 38cm and reasonably in front: ONE single combined turn (centering + foot offset!)
            if action in ("kick", "pick_up") and dist_pre is not None and dist_pre <= 0.38 and abs(err_deg) < 22.0:
                foot_deg = (-10.0 if locked_foot_y >= 0.0 else 10.0) if action == "kick" else 0.0
                net_deg = err_deg + foot_deg
                logger.info("VLM Final Kick Lineup: x=%.2f dist=%.2fm net_turn=%+.0f°", det.x_norm, dist_pre, net_deg)
                if abs(net_deg) >= 5.0:
                    self.duck.turn_degrees(net_deg)
                    time.sleep(0.22)
                need = max(0.0, dist_pre - 0.095)
                if need >= 0.03:
                    self.duck.walk_distance("forward", meters=need, fast=False, obstacle_stop_cm=9)
                arrived = True
                break

            # Otherwise center cleanly first before walking forward
            if abs(err_deg) >= 5.0:
                self.duck.turn_degrees(err_deg)
                time.sleep(0.32)
                if abs(err_deg) >= 15.0:
                    det = None
                    continue

            c_cm = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
            dist_m = (c_cm / 100.0) if (c_cm is not None and 10 <= c_cm <= 160) else det.ahead_m
            if dist_m is not None:
                last_dist_m = dist_m
            logger.info("VLM Approach step %d: x=%.2f err=%.0f° dist=%s ToF=%s", step + 1, det.x_norm, err_deg, dist_m, c_cm)

            if action == "approach" and dist_m is not None and dist_m <= 0.30:
                arrived = True
                break

            chunk_m = min(0.45, max(0.18, (dist_m - 0.18) * 0.65)) if dist_m is not None else 0.32
            res_w = self.duck.walk_distance("forward", meters=chunk_m, fast=False, obstacle_stop_cm=12)
            if last_dist_m is not None:
                last_dist_m = max(0.0, last_dist_m - float(res_w.get("traveled_m") or 0.0))
            if res_w.get("stopped_obstacle"):
                arrived = True
                break
            pitch = 0.36 if (dist_m is not None and dist_m < 0.55) else 0.24
            for _ in range(5):
                self.duck.head(0.24 if pitch > 0.30 else 0.0, pitch, 0.0, 0.0, alpha=0.55)
                time.sleep(0.03)
            time.sleep(0.32)
            det = None

        self.duck.flashlight(False, color="cyan")
        if abort_evt.is_set() or self.duck.fallen or self.duck.picked_up:
            return {"ok": False, "aborted": True}

        if action == "kick":
            if not arrived:
                self.duck.do("curious", wait_s=0.8)
                self._speak_reflex(f"I lost sight of the {target} before reaching it!")
                return {"ok": False, "found": True, "arrived": False, "target": target}
            for _ in range(5):
                self.duck.head(0.0, 0.0, 0.0, 0.0, alpha=0.5)
                time.sleep(0.03)
            time.sleep(0.60)
            skill = "kick_left" if locked_foot_y >= 0.0 else "kick_right"
            logger.info("VLM Firing %s (last_x=%.2f)", skill, last_x)
            self.duck.do(skill, wait_s=1.3)
            if not self.duck.fallen:
                self.duck.sound("wheee")
                self.duck.do("laugh", wait_s=0.8)
                self.mood.on_action_success(f"kicked {target}")
            return {"ok": not self.duck.fallen, "found": True, "arrived": True, "action": skill, "target": target, "via": "vlm"}

        if action == "pick_up":
            res = self.duck.ground_pick_with_beak()
            return {**res, "found": True, "arrived": arrived, "target": target, "via": "vlm"}

        self.duck.sound("greet")
        self.duck.do("excited", wait_s=0.9)
        self.mood.on_action_success(f"approached {target}")
        return {"ok": True, "found": True, "arrived": arrived, "action": "approach", "target": target, "via": "vlm"}

    # ---- Blazing-Fast 80 FPS Open-Vocab + Gemma 4 VLM Fallback Hunt & Act ----

    def fast_hunt_and_act(
        self,
        target: str,
        action: str,
        abort_evt: threading.Event,
    ) -> dict[str, Any]:
        """Real-time YOLOWorld visual servoing: 360° fast sweep -> curved approach -> kick/pick_up/greet!"""
        if not self.duck.allow_walking:
            return {"ok": False, "reason": "Floor Mode is OFF"}
        self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
        if self.duck.policy != "walk" or self.duck.fallen:
            st = self.duck.ensure_standing()
            if not st.get("ok"):
                if st.get("fallen"):
                    self._speak_reflex("I am on my side right now! Set me on my feet first!")
                return {"ok": False, "reason": st.get("reason", "Could not stand up")}

        aliases = expand_target_aliases(target)
        self.tracker.ensure_classes(aliases)
        self.tracker.locked_target = target
        is_person = "person" in aliases
        is_tall_can = any(k in target.lower() for k in ("can", "bottle"))

        head_pitch = -0.24 if is_person else 0.24
        for _ in range(5):
            self.duck.head(0.0, head_pitch, 0.0, 0.0, alpha=0.50)
            time.sleep(0.03)
        time.sleep(0.28)  # let head settle & flush ~180ms WebRTC H.264 pipeline buffer!

        def _grab_and_find(
            conf: float = 0.25,
            floor_filter: bool = True,
            searching: bool = False,
            prev_xy: Optional[tuple[float, float]] = None,
        ) -> Optional[Detection]:
            try:
                # Full 960px sharp search during Phase 1 spots tiny floor cartons across the room (~16ms on M4 Max!)
                img = self.duck.grab_frame_bgr(max_width=960 if searching else 640)
            except Exception:
                return None
            dets = self.tracker.detect_bgr(img, conf=conf, imgsz=960 if searching else 640)
            self._enrich_3d(dets)
            with self._latest_frame_lock:
                self._latest_frame_bgr = cv2.resize(img, (640, 360)) if img.shape[1] != 640 else img
            matches = [d for d in dets if d.label in aliases]
            if floor_filter and not is_person:
                filtered = []
                for d in matches:
                    if d.h_norm < 0.035:
                        continue
                    # Strict furniture/wall rejection during Phase 1 search; relaxed during active lock
                    if searching:
                        if d.bottom_y_norm < 0.36:
                            continue
                        if d.w_norm > 0.55 or d.h_norm > 0.65:
                            continue
                        if d.x_norm < 0.05 or d.x_norm > 0.95:
                            continue
                        if d.ahead_m is not None and (d.ahead_m < 0.08 or d.ahead_m > 2.60):
                            continue
                        if d.ahead_m is None and d.bottom_y_norm < 0.72:
                            continue
                    else:
                        if d.bottom_y_norm < 0.16:
                            continue
                        if d.w_norm > 0.75 and d.h_norm > 0.75:
                            continue
                    filtered.append(d)
                matches = filtered
            if not matches:
                return None

            def _score(d: Detection) -> float:
                on_floor = 0.25 if (d.ahead_m is not None and 0.10 <= d.ahead_m <= 2.3) else 0.0
                if prev_xy is not None:
                    # Strong continuity lock onto the object we're already walking toward!
                    dist_px = math.hypot(d.x_norm - prev_xy[0], d.y_norm - prev_xy[1])
                    prox_bonus = max(-0.45, 0.45 - 1.1 * dist_px)
                    return d.conf + on_floor + prox_bonus
                center_bonus = 0.12 * (1.0 - abs(d.x_norm - 0.5) * 2.0)
                return d.conf + on_floor + center_bonus + 0.10 * min(d.h_norm, 0.4)

            matches.sort(key=_score, reverse=True)
            return matches[0]

        try:
            # Phase 1: Smart Wall-E active search!
            # 1) Check straight ahead + close toe peek + quick head glances LEFT/RIGHT (±35°) BEFORE spinning body!
            det: Optional[Detection] = None
            started_looking_down = False
            glance_turn_deg = 0.0

            if not abort_evt.is_set() and not self.duck.fallen and not self.duck.picked_up:
                det = _grab_and_find(conf=0.16, floor_filter=True, searching=True)
                logger.info("YOLO Search front for %r -> %s", target, det)
                if det is None and not is_person:
                    # Peek down right at ChoCho's toes first!
                    for _ in range(6):
                        self.duck.head(0.26, 0.42, 0.0, 0.0, alpha=0.55)
                        time.sleep(0.035)
                    time.sleep(0.36)
                    det = _grab_and_find(conf=0.15, floor_filter=True, searching=True)
                    logger.info("YOLO Search toes for %r -> %s", target, det)
                    if det is not None:
                        started_looking_down = True
                if det is None:
                    # Wall-E curious head glances left & right (±0.55 rad) before turning body!
                    for g_label, g_yaw, g_deg in [("head-left", 0.55, 34.0), ("head-right", -0.55, -34.0)]:
                        if abort_evt.is_set() or self.duck.fallen or self.duck.picked_up:
                            return {"ok": False, "aborted": True}
                        for _ in range(5):
                            self.duck.head(0.08, head_pitch, g_yaw, 0.0, alpha=0.55)
                            time.sleep(0.03)
                        time.sleep(0.34)
                        det = _grab_and_find(conf=0.16, floor_filter=True, searching=True)
                        logger.info("YOLO Search %s for %r -> %s", g_label, target, det)
                        if det is not None:
                            glance_turn_deg = g_deg
                            break
                    # Return head forward; if spotted on a side glance, pivot body smoothly toward it!
                    for _ in range(5):
                        self.duck.head(0.0, head_pitch, 0.0, 0.0, alpha=0.55)
                        time.sleep(0.03)
                    if det is not None and abs(glance_turn_deg) > 1.0:
                        self.duck.turn_degrees(glance_turn_deg)
                        time.sleep(0.30)
                        refound = _grab_and_find(conf=0.16, floor_filter=True, searching=True)
                        if refound is not None:
                            det = refound

            if det is not None:
                self.duck.flashlight(True, color="green", brightness=0.85)
                self.duck.sound("inquire")
            else:
                # Before turning in circles, ask Gemma 4 E4B VLM (~0.7s) directly on the front & toe views!
                # Gemma 4 understands arbitrary custom cartons/boxes/objects that tiny 25MB YOLOWorld-s misses!
                vlm_det: Optional[Detection] = None
                if not is_person and not abort_evt.is_set() and not self.duck.fallen and not self.duck.picked_up:
                    for v_lbl, v_head in [("vlm-front", (0.0, head_pitch, 0.0, 0.0)), ("vlm-toes", (0.32, 0.45, 0.0, 0.0))]:
                        for _ in range(5):
                            self.duck.head(*v_head, alpha=0.55)
                            time.sleep(0.03)
                        time.sleep(0.32)
                        try:
                            v_img = self.duck.grab_frame_bgr(max_width=640)
                            vlm_det = self._vlm_locate_on_floor(v_img, target)
                        except Exception:
                            vlm_det = None
                        if vlm_det is not None:
                            logger.info("Found %r via %s -> switching to Gemma4 VLM guided approach!", target, v_lbl)
                            return self._vlm_approach_and_act(target, action, vlm_det, abort_evt)
                    for _ in range(5):
                        self.duck.head(0.0, head_pitch, 0.0, 0.0, alpha=0.55)
                        time.sleep(0.03)

                # If STILL not in front: at most 3 crisp 90° turns (never 6 mindless circles!), checking YOLO + VLM!
                for step in range(3):
                    if abort_evt.is_set() or self.duck.fallen or self.duck.picked_up:
                        return {"ok": False, "aborted": True}
                    self.duck.flashlight(True, color="yellow", brightness=0.5)
                    c = self.duck.tof.center_cm
                    if c is not None and c < 30:
                        self.duck.move_sync(vx=-0.20, vy=0.0, vyaw=0.0, duration_s=0.35)
                    self.duck.turn_degrees(-90.0)
                    time.sleep(0.36)
                    det = _grab_and_find(conf=0.16, floor_filter=True, searching=True)
                    logger.info("YOLO Body-Scan %d/3 for %r -> %s", step + 1, target, det)
                    if det is not None:
                        self.duck.flashlight(True, color="green", brightness=0.85)
                        self.duck.sound("inquire")
                        break
                    if not is_person:
                        try:
                            v_img = self.duck.grab_frame_bgr(max_width=640)
                            vlm_det = self._vlm_locate_on_floor(v_img, target)
                        except Exception:
                            vlm_det = None
                        if vlm_det is not None:
                            logger.info("Found %r via VLM on Body-Scan %d/3!", target, step + 1)
                            return self._vlm_approach_and_act(target, action, vlm_det, abort_evt)

            if det is None:
                self.duck.flashlight(False, color="yellow")
                return {"ok": False, "found": False, "reason": f"Neither YOLO nor Gemma 4 saw {target}"}

            # Phase 2: SILKY-SMOOTH 22 Hz CLOSED-LOOP IMU-HEADING visual servoing!
            # Instead of open-loop blind spinning between frames (which causes left/right overshoot!),
            # YOLO updates exact `goal_yaw = duck.yaw + bearing_rad` while the 22 Hz keeper tracks
            # live 15 Hz `duck.yaw` down to ±5° with ZERO ping-pong oscillation!
            def _wrap_pi(a: float) -> float:
                while a > math.pi:
                    a -= 2.0 * math.pi
                while a < -math.pi:
                    a += 2.0 * math.pi
                return a

            def _det_bearing(d: Detection, foot_offset_y: float = 0.0) -> float:
                if d.ahead_m is not None and d.left_m is not None and d.ahead_m > 0.05:
                    return math.atan2(d.left_m - foot_offset_y, d.ahead_m)
                return (0.5 - d.x_norm) * math.radians(60.0)

            servo_state: dict[str, Any] = {
                "mode": "idle",      # "idle" | "track" | "pivot"
                "vx": 0.0,
                "vy": 0.0,
                "goal_yaw": _wrap_pi(self.duck.yaw + _det_bearing(det)),
                "pivot_vyaw": 0.0,
            }
            vel_active = threading.Event()
            vel_stop = threading.Event()

            def _vel_keeper() -> None:
                while not vel_stop.is_set():
                    if vel_active.is_set():
                        m = servo_state["mode"]
                        if m == "track":
                            y_err = _wrap_pi(servo_state["goal_yaw"] - self.duck.yaw)
                            if abs(y_err) <= math.radians(6.0):
                                vx_k, vy_k, vyaw_k = servo_state["vx"], servo_state["vy"], 0.0
                            elif abs(y_err) > math.radians(24.0):
                                # Clean in-place pivot until within 24° of target, then blend forward!
                                vx_k, vy_k = 0.0, 0.0
                                vyaw_k = 1.75 if y_err > 0 else -1.45
                            else:
                                # Keep vyaw above velstand's laminate deadband (>= 1.05 rad/s) so ChoCho never stalls in place!
                                vx_k, vy_k = servo_state["vx"], servo_state["vy"]
                                raw_w = y_err * (3.2 if y_err > 0 else 2.8)
                                vyaw_k = max(1.05, min(1.55, raw_w)) if y_err > 0 else min(-0.95, max(-1.35, raw_w))
                            self.duck.stream_rpc.notify("robot.move", {"vx": vx_k, "vy": vy_k, "vyaw": vyaw_k})
                        elif m == "pivot":
                            self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": servo_state["pivot_vyaw"]})
                        else:
                            self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
                    time.sleep(0.045)

            vel_thread = threading.Thread(target=_vel_keeper, daemon=True)
            vel_thread.start()

            t_start = time.monotonic()
            arrived = False
            arrived_by_slip = False
            last_x = det.x_norm
            last_y = det.y_norm
            last_bottom_y = det.bottom_y_norm
            last_h = det.h_norm
            max_seen_h = det.h_norm
            max_seen_w = det.w_norm
            last_ahead_m: Optional[float] = det.ahead_m
            last_left_m: Optional[float] = det.left_m
            last_3d_xy: tuple[float, float] = self.duck.odom_xy
            last_3d_yaw: float = self.duck.yaw
            if last_ahead_m is None:
                c0 = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
                if c0 is not None and 12 <= c0 <= 65:
                    last_ahead_m = c0 / 100.0
                    last_left_m = (0.5 - det.x_norm) * last_ahead_m * 0.9
            recent_w: list[float] = [det.w_norm]
            recent_h: list[float] = [det.h_norm]
            lost_since: Optional[float] = None
            tick_num = 0
            track_pitch = 0.36 if started_looking_down else (head_pitch if not is_person else -0.24)
            max_chase_s = 16.0
            stall_anchor_xy = self.duck.odom_xy
            stall_anchor_ts = time.monotonic()
            # Account for front-edge vs object-center (+3cm) + laminate foot slip (+3cm) so foot swings THROUGH target!
            target_ahead_m = 0.105 if action == "kick" else (0.12 if action == "pick_up" else (0.50 if is_person else 0.24))

            # Lock chosen kick foot ONCE (+5.5cm left foot OR -5.5cm right foot) so ChoCho never flips
            # between feet at y≈0 and puts the object squarely on the kicking foot instead of between its legs!
            locked_foot_y: Optional[float] = None
            if action == "kick":
                init_y = last_left_m if last_left_m is not None else (0.5 - det.x_norm)
                locked_foot_y = 0.055 if init_y >= 0.0 else -0.055

            def _under_beak_est() -> tuple[Optional[float], Optional[float]]:
                """Project odometry displacement onto heading to track object under the beak to ±1cm!"""
                if last_ahead_m is None:
                    return None, last_left_m
                dx = self.duck.odom_xy[0] - last_3d_xy[0]
                dy = self.duck.odom_xy[1] - last_3d_xy[1]
                fwd = dx * math.cos(last_3d_yaw) + dy * math.sin(last_3d_yaw)
                lat = -dx * math.sin(last_3d_yaw) + dy * math.cos(last_3d_yaw)
                rem = max(0.0, last_ahead_m - fwd)
                lft = (last_left_m - lat) if last_left_m is not None else None
                return rem, lft

            try:
                while (time.monotonic() - t_start) < max_chase_s and not abort_evt.is_set() and not self.duck.fallen and not self.duck.picked_up:
                    tick_num += 1
                    self.duck._mute_mic(0.8)
                    det = _grab_and_find(conf=0.18, floor_filter=True, searching=False, prev_xy=(last_x, last_y))
                    c_cm = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm

                    est_rem_m, est_left_m = _under_beak_est()
                    looked_down = track_pitch >= 0.30

                    # Close-in background-jump rejection: once within 34cm (or cropped at the
                    # bottom edge by>=0.92), a sudden jump far into the background means the real
                    # target slipped under ChoCho's beak and YOLO latched onto background clutter.
                    # Dropping it to `det = None` hands off cleanly to Under-Beak Odometry Glide!
                    if det is not None and not is_person:
                        far_jump = (
                            est_rem_m is not None
                            and est_rem_m <= 0.34
                            and det.ahead_m is not None
                            and det.ahead_m > (est_rem_m + 0.22)
                        )
                        upward_jump = (
                            last_bottom_y >= 0.92
                            and det.bottom_y_norm < 0.65
                            and (est_rem_m is None or est_rem_m <= 0.38)
                        )
                        if far_jump or upward_jump:
                            logger.info(
                                "Rejected close-in background jump (est_rem=%s -> %.0fcm, by=%.2f -> %.2f, ToF=%s) -> Under-Beak Glide!",
                                None if est_rem_m is None else f"{est_rem_m*100:.0f}cm",
                                (det.ahead_m or 0.0) * 100,
                                last_bottom_y,
                                det.bottom_y_norm,
                                c_cm,
                            )
                            det = None

                    if det is None:
                        now_m = time.monotonic()
                        if lost_since is None:
                            lost_since = now_m
                        lost_dur = now_m - lost_since
                        # UNDER-THE-BEAK ODOMETRY GLIDE (exact Pollen soccer trick!):
                        # If the target slipped below the camera lens at <= 38cm, glide smoothly straight
                        # in using live odometry until est_rem_m reaches kick_x_m = 14.5cm!
                        if action in ("kick", "pick_up") and est_rem_m is not None and est_rem_m <= 0.38:
                            foot_y = locked_foot_y if (action == "kick" and locked_foot_y is not None) else 0.0
                            # Since vy=0 on laminate, trigger arrival immediately the instant forward distance hits target_ahead_m!
                            fwd_ok = (est_rem_m <= target_ahead_m) or (c_cm is not None and c_cm <= 9)
                            if fwd_ok:
                                logger.info(
                                    "YOLO 3D Under-Beak ARRIVED! (est_rem=%.1fcm est_left=%s foot_y=%+.1fcm c_cm=%s)",
                                    est_rem_m * 100,
                                    None if est_left_m is None else f"{est_left_m*100:+.1f}cm",
                                    foot_y * 100,
                                    c_cm,
                                )
                                arrived = True
                                arrived_by_slip = True
                                break
                            if lost_dur < 3.0:
                                # Pure forward glide (zero vy strafe: sideways vy stalls forward grip on laminate!)
                                servo_state["mode"] = "track"
                                servo_state["vx"] = 0.0 if fwd_ok else 0.24
                                servo_state["vy"] = 0.0
                                vel_active.set()
                                if tick_num % 4 == 1:
                                    logger.info(
                                        "Under-Beak Odom Glide #%d: est_rem=%.1fcm est_left=%s goal_y=%+.1fcm vx=%.2f ToF=%s",
                                        tick_num, est_rem_m * 100,
                                        None if est_left_m is None else f"{est_left_m*100:+.1f}cm",
                                        foot_y * 100, servo_state["vx"], c_cm,
                                    )
                                time.sleep(0.05)
                                continue

                        was_at_toes = (
                            (est_rem_m is not None and est_rem_m <= 0.19)
                            or (c_cm is not None and c_cm <= 13)
                        )
                        if action in ("kick", "pick_up") and lost_dur >= 0.35 and was_at_toes:
                            logger.info(
                                "YOLO 3D Hunt arrived (at toes: est_rem=%s last_by=%.2f c_cm=%s)",
                                None if est_rem_m is None else round(est_rem_m, 2), last_bottom_y, c_cm,
                            )
                            arrived = True
                            arrived_by_slip = True
                            break
                        if lost_dur >= 3.5:
                            logger.info("YOLO Hunt lost target after %.1fs (est_rem=%s max_w=%.2f c_cm=%s)", lost_dur, est_rem_m, max_seen_w, c_cm)
                            break
                        if lost_dur < 1.1:
                            servo_state["mode"] = "track"
                            servo_state["vx"] = 0.0
                            servo_state["vy"] = 0.0
                            if not is_person:
                                if last_y < 0.40 and track_pitch > 0.14:
                                    track_pitch = max(0.14, track_pitch - 0.03)
                                elif last_y > 0.72 and track_pitch < 0.40:
                                    track_pitch = min(0.40, track_pitch + 0.03)
                                neck_p = max(0.0, (track_pitch - 0.18) * 1.05)
                                self.duck.head(neck_p, track_pitch, 0.0, 0.0, alpha=0.45)
                        else:
                            servo_state["mode"] = "pivot"
                            servo_state["pivot_vyaw"] = 1.65 if last_x < 0.5 else -1.35
                        vel_active.set()
                        time.sleep(0.05)
                        continue

                    lost_since = None
                    last_x = det.x_norm
                    last_y = det.y_norm
                    last_bottom_y = det.bottom_y_norm
                    last_h = det.h_norm
                    if det.ahead_m is not None:
                        # Under-22cm jump guard: once right at the target's toes, ignore sudden >+12cm background flickers!
                        if est_rem_m is not None and est_rem_m <= 0.22 and det.ahead_m > (est_rem_m + 0.12):
                            logger.debug("Ignored stray close-in distance jump %.2fm -> %.2fm", est_rem_m, det.ahead_m)
                        else:
                            last_ahead_m = det.ahead_m
                            last_left_m = det.left_m
                            last_3d_xy = self.duck.odom_xy
                            last_3d_yaw = self.duck.yaw
                            est_rem_m = det.ahead_m
                            est_left_m = det.left_m
                    elif last_ahead_m is None and c_cm is not None and 12 <= c_cm <= 65:
                        last_ahead_m = c_cm / 100.0
                        last_left_m = (0.5 - det.x_norm) * last_ahead_m * 0.9
                        last_3d_xy = self.duck.odom_xy
                        last_3d_yaw = self.duck.yaw
                        est_rem_m = last_ahead_m
                        est_left_m = last_left_m
                    recent_w.append(det.w_norm)
                    recent_h.append(det.h_norm)
                    if len(recent_w) > 3:
                        recent_w.pop(0)
                        recent_h.pop(0)
                    med_w = sorted(recent_w)[len(recent_w) // 2]
                    med_h = sorted(recent_h)[len(recent_h) // 2]
                    max_seen_h = max(max_seen_h, med_h)
                    max_seen_w = max(max_seen_w, med_w)
                    err = 0.5 - det.x_norm  # + = target on LEFT -> turn LEFT (+vyaw)
                    # Inside final 75cm for kicks, aim directly for the locked kicking foot (±5.5cm) so
                    # walking straight brings the object onto the swinging foot, NOT the gap between legs!
                    aim_foot_y = (
                        locked_foot_y
                        if (action == "kick" and locked_foot_y is not None and est_rem_m is not None and est_rem_m <= 0.75)
                        else 0.0
                    )
                    bearing = _det_bearing(det, foot_offset_y=aim_foot_y)
                    # Delay-compensated yaw: align H.264 video capture time (~180ms lag) with live IMU yaw!
                    frame_yaw = self.duck.yaw_at(time.monotonic() - 0.18)
                    raw_goal = _wrap_pi(frame_yaw + bearing)
                    servo_state["goal_yaw"] = _wrap_pi(
                        servo_state["goal_yaw"] + 0.45 * _wrap_pi(raw_goal - servo_state["goal_yaw"])
                    )

                    # Continuous proportional head-pitch tracking keeps the target centered vertically (y ≈ 0.55)
                    if not is_person:
                        v_err = det.y_norm - 0.55
                        if abs(v_err) > 0.07:
                            track_pitch = max(0.08, min(0.42, track_pitch + v_err * 0.22))
                        neck_p = max(0.0, (track_pitch - 0.18) * 1.10)
                        self.duck.head(neck_p, track_pitch, 0.0, 0.0, alpha=0.45)
                        looked_down = track_pitch >= 0.30

                    if tick_num % 4 == 1:
                        logger.info(
                            "YOLO 3D Servo #%d: x=%.2f y=%.2f bear=%+.0f° est_rem=%s est_left=%s by=%.2f hp=%.2f ToF=%s",
                            tick_num, det.x_norm, det.y_norm, math.degrees(bearing),
                            None if est_rem_m is None else f"{est_rem_m*100:.0f}cm",
                            None if est_left_m is None else f"{est_left_m*100:+.0f}cm",
                            det.bottom_y_norm, track_pitch, c_cm,
                        )

                    # EXACT 3D Floor-Plane Arrival: glide all the way down to kick_x_m = 14.5cm!
                    # NEVER stop early at 26cm just because bottom_y == 1.0 — let odometry carry ChoCho all the way in!
                    if action in ("kick", "pick_up"):
                        close_by_3d = (
                            est_rem_m is not None
                            and est_rem_m <= (target_ahead_m + 0.015)
                            and (est_left_m is None or abs(est_left_m) <= 0.085)
                        )
                        close_by_tof = (c_cm is not None and c_cm <= 9)
                        clipped_no_3d = (
                            est_rem_m is None
                            and looked_down
                            and det.bottom_y_norm >= 0.99
                            and (max_seen_w >= 0.18 or max_seen_h >= 0.45)
                        )
                        if (close_by_3d or close_by_tof or clipped_no_3d) and abs(err) <= 0.24:
                            logger.info(
                                "YOLO 3D Hunt ARRIVED for %s! (est_rem=%s est_left=%s x=%.2f by=%.2f ToF=%s)",
                                action,
                                None if est_rem_m is None else f"{est_rem_m*100:.1f}cm",
                                None if est_left_m is None else f"{est_left_m*100:+.1f}cm",
                                det.x_norm, det.bottom_y_norm, c_cm,
                            )
                            arrived = True
                            break
                        if (close_by_3d or close_by_tof or clipped_no_3d) and abs(err) > 0.24:
                            servo_state["mode"] = "track"
                            servo_state["vx"] = 0.0
                            servo_state["vy"] = 0.0
                            vel_active.set()
                            time.sleep(0.05)
                            continue
                    else:
                        if is_person:
                            if (est_rem_m is not None and est_rem_m <= 0.55) or (c_cm is not None and c_cm <= 50) or det.h_norm >= 0.70:
                                arrived = True
                                break
                        else:
                            if (est_rem_m is not None and est_rem_m <= 0.25) or (c_cm is not None and c_cm <= 24) or (looked_down and det.bottom_y_norm >= 0.90):
                                arrived = True
                                break

                    # Progress / stall watchdog: NEVER sit frozen for 28s if already right at the object or blocked!
                    moved_since_anchor = math.hypot(
                        self.duck.odom_xy[0] - stall_anchor_xy[0],
                        self.duck.odom_xy[1] - stall_anchor_xy[1],
                    )
                    if moved_since_anchor >= 0.025:
                        stall_anchor_xy = self.duck.odom_xy
                        stall_anchor_ts = time.monotonic()
                    elif (time.monotonic() - stall_anchor_ts) >= 3.2:
                        near_obj = (
                            (est_rem_m is not None and est_rem_m <= 0.24)
                            or (c_cm is not None and c_cm <= 22)
                            or det.bottom_y_norm >= 0.98
                        )
                        if near_obj:
                            logger.info(
                                "YOLO 3D Stall-Watchdog ARRIVED at target! (est_rem=%s by=%.2f ToF=%s)",
                                None if est_rem_m is None else f"{est_rem_m*100:.1f}cm",
                                det.bottom_y_norm, c_cm,
                            )
                            arrived = True
                            break
                        if (time.monotonic() - stall_anchor_ts) >= 5.5:
                            logger.info("YOLO 3D Stall-Watchdog aborting stalled chase (ToF=%s)", c_cm)
                            break

                    # Smooth continuous bipedal stride above velstand deadband (zero vy strafe on laminate!)
                    is_near = (est_rem_m is not None and est_rem_m <= 0.45) or (med_w >= 0.12 or det.bottom_y_norm >= 0.88)
                    servo_state["mode"] = "track"
                    servo_state["vx"] = 0.24 if is_near else 0.32
                    servo_state["vy"] = 0.0
                    vel_active.set()
                    time.sleep(0.05)
            finally:
                vel_active.clear()
                vel_stop.set()
                vel_thread.join(timeout=0.5)

            # Stop walking cleanly and stabilize!
            for _ in range(5):
                self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
                time.sleep(0.03)
            for _ in range(4):
                self.duck.head(0.0, 0.0, 0.0, 0.0, alpha=0.5)
                time.sleep(0.03)
            self.duck.flashlight(False, color="green")

            if abort_evt.is_set() or self.duck.fallen:
                return {"ok": False, "aborted": True}

            if action in ("kick", "pick_up") and not arrived:
                self.duck.do("curious", wait_s=0.8)
                self._speak_reflex(f"Wait, I lost sight of the {target} before reaching it!")
                return {"ok": False, "found": True, "arrived": False, "target": target}

            # Phase 3: Exact 3D Payoff Stunt (closed-loop odometry final step if still > 16cm!)
            final_rem_m, final_left_m = _under_beak_est()

            if action == "kick":
                c_now = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
                if final_rem_m is not None and final_rem_m > 0.125 and (c_now is None or c_now > 10):
                    # Closed-loop odometry step: walk exact remaining cm to target_ahead_m = 10.5cm
                    need_m = min(0.18, final_rem_m - 0.105)
                    x0, y0 = self.duck.odom_xy
                    yaw0 = self.duck.yaw
                    t_step = time.monotonic()
                    logger.info("Closed-loop odom final step: need=%.1fcm (rem=%.1fcm ToF=%s)", need_m * 100, final_rem_m * 100, c_now)
                    while (time.monotonic() - t_step) < 2.2 and not abort_evt.is_set() and not self.duck.fallen:
                        dx = self.duck.odom_xy[0] - x0
                        dy = self.duck.odom_xy[1] - y0
                        fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
                        c_live = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
                        if fwd >= need_m or (c_live is not None and c_live <= 10):
                            break
                        self.duck.stream_rpc.notify("robot.move", {"vx": 0.20, "vy": 0.0, "vyaw": 0.0})
                        time.sleep(0.04)
                    for _ in range(5):
                        self.duck.stream_rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
                        time.sleep(0.03)
                    final_rem_m, final_left_m = _under_beak_est()
                for _ in range(5):
                    self.duck.head(0.0, 0.0, 0.0, 0.0, alpha=0.5)
                    time.sleep(0.03)
                time.sleep(0.60)  # Exact Pollen ready_ms = 600ms neutral-head settle!
                # Pick foot from locked_foot_y / exact 3D lateral offset if available, else image x!
                if locked_foot_y is not None and final_left_m is not None and abs(final_left_m) < 0.02:
                    skill = "kick_left" if locked_foot_y >= 0.0 else "kick_right"
                elif final_left_m is not None:
                    skill = "kick_left" if final_left_m >= 0.0 else "kick_right"
                else:
                    skill = "kick_left" if last_x <= 0.50 else "kick_right"
                logger.info(
                    "Firing %s (3d_rem=%s 3d_left=%s last_x=%.2f)",
                    skill,
                    None if final_rem_m is None else f"{final_rem_m*100:.1f}cm",
                    None if final_left_m is None else f"{final_left_m*100:+.1f}cm",
                    last_x,
                )
                self.duck.do(skill, wait_s=1.3)
                if not self.duck.fallen:
                    self.duck.sound("wheee")
                    self.duck.do("laugh", wait_s=0.8)
                    self.mood.on_action_success(f"kicked {target}")
                return {"ok": not self.duck.fallen, "found": True, "arrived": arrived, "action": skill, "target": target}

            if action == "pick_up":
                res = self.duck.ground_pick_with_beak()
                if res.get("holding"):
                    self.duck.sound("coo")
                    self.mood.on_action_success(f"grabbed {target}")
                else:
                    self.duck.sound("inquire")
                return {**res, "found": True, "arrived": arrived, "target": target}

            if is_person:
                self.duck.look_preset("up")
            self.duck.sound("greet")
            self.duck.do("excited", wait_s=0.9)
            self.mood.on_action_success(f"approached {target}")
            return {"ok": True, "found": True, "arrived": arrived, "action": "approach", "target": target}
        finally:
            self.tracker.locked_target = None
