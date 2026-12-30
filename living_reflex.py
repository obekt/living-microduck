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

import logging
import math
import random
import threading
import time
from typing import Any, Callable, Optional

import cv2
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
        # Boredom rises slowly when nobody interacts; annoyance cools down gently over ~90s
        self.boredom = min(100.0, self.boredom + (0.6 if someone_present else 1.2) * dt)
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
        self.free_will_roam = False
        self.follow_mode = False
        self.phone_police_active = False

        # Internal state
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._prev_picked_up = False
        self._prev_fallen = False
        self._last_startle_ts = 0.0
        self._last_roam_ts = 0.0
        self._phone_seen_since = 0.0
        self._last_phone_roast_ts = 0.0
        self._last_glance_ts = 0.0
        self._idle_yaw = 0.0
        self._idle_pitch = -0.10
        self._smooth_yaw = 0.0
        self._smooth_pitch = -0.12
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_frame_lock = threading.Lock()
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
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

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

        # 6. Live Eye Contact + Expressive Wall-E Idle Breathing/Glances
        # Suppress head glances while holding an item in beak (prevents dropping it!)
        if self.eye_contact_enabled and now >= self._hearing_perk_until and not self.duck.beak_grip.holds:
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
                    self._idle_pitch = random.uniform(-0.24, 0.10)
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

    # ---- Hardware Reflex Handlers ----

    def _reflex_picked_up(self) -> None:
        line = random.choice(PICKUP_PROTESTS)
        self._emit({"type": "reflex", "name": "picked_up", "text": line})
        try:
            self.duck.flashlight(True, color="red", brightness=1.0)
            self.duck.sound("alarm")
            self.speaker.speak(line)
        except Exception as e:
            logger.debug("picked_up reflex err: %s", e)

    def _reflex_put_down(self) -> None:
        line = random.choice(PUTDOWN_LINES)
        self._emit({"type": "reflex", "name": "put_down", "text": line})
        try:
            self.duck.flashlight(False, color="red")
            self.duck.do("defiant", wait_s=1.0)
            self.speaker.speak(line)
        except Exception as e:
            logger.debug("put_down reflex err: %s", e)

    def _reflex_fallen_cry(self) -> None:
        try:
            self.duck.sound("alarm")
            self.speaker.speak("Whoa, I tipped over! Stand me back on my feet!")
        except Exception as e:
            logger.debug("fallen_cry err: %s", e)

    def _reflex_recovered(self) -> None:
        line = random.choice(FALL_RECOVER_LINES)
        self._emit({"type": "reflex", "name": "recovered", "text": line})
        try:
            time.sleep(0.8)
            self.duck.flashlight(False, color="red")
            self.duck.do("defiant", wait_s=1.0)
            self.speaker.speak(line)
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
            self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
            self.duck.flashlight(False, color="yellow")
        except Exception as e:
            logger.debug("startle reflex err: %s", e)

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
            self.duck.head(0.0, -0.10, 0.0, 0.0, alpha=0.35)
            self.active_behavior = "living_idle"

    # ---- Blazing-Fast 58 FPS Open-Vocab Hunt & Act (5-8s Beer Can Kick!) ----

    def fast_hunt_and_act(
        self,
        target: str,
        action: str,
        abort_evt: threading.Event,
    ) -> dict[str, Any]:
        """Real-time YOLOWorld visual servoing: 360° fast sweep -> curved approach -> kick/pick_up/greet!"""
        if not self.duck.allow_walking:
            return {"ok": False, "reason": "Floor Mode is OFF"}
        if self.duck.policy != "walk" or self.duck.fallen:
            st = self.duck.ensure_standing()
            if not st.get("ok"):
                if st.get("fallen"):
                    self.speaker.speak("I am on my side right now! Set me on my feet first!")
                return {"ok": False, "reason": st.get("reason", "Could not stand up")}

        aliases = expand_target_aliases(target)
        self.tracker.ensure_classes(aliases)
        self.tracker.locked_target = target
        is_person = "person" in aliases
        is_tall_can = any(k in target.lower() for k in ("can", "bottle"))

        head_pitch = -0.24 if is_person else 0.18
        for _ in range(4):
            self.duck.head(0.0, head_pitch, 0.0, 0.0, alpha=0.45)
            time.sleep(0.03)

        def _grab_and_find(conf: float = 0.25, floor_filter: bool = True) -> Optional[Detection]:
            try:
                img = self.duck.grab_frame_bgr(max_width=640)
            except Exception:
                return None
            dets = self.tracker.detect_bgr(img, conf=conf, imgsz=640)
            self._enrich_3d(dets)
            with self._latest_frame_lock:
                self._latest_frame_bgr = img
            matches = [d for d in dets if d.label in aliases]
            if floor_filter and not is_person:
                matches = [d for d in matches if d.bottom_y_norm >= 0.30 and d.h_norm >= 0.08]
            if not matches:
                return None
            exact = [d for d in matches if d.label == aliases[0]]
            pool = exact if exact else matches
            pool.sort(key=lambda d: d.conf + 0.15 * d.h_norm, reverse=True)
            return pool[0]

        try:
            # Phase 1: ONE snappy 360° sweep (8 x 48° ~ 7s max — NEVER 28s of blind Roomba spinning!)
            det: Optional[Detection] = None
            for step in range(8):
                if abort_evt.is_set() or self.duck.fallen:
                    return {"ok": False, "aborted": True}
                det = _grab_and_find(conf=0.22, floor_filter=True)
                logger.info("YOLO Search %d/8 for %r -> %s", step + 1, target, det)
                if det is not None:
                    self.duck.flashlight(True, color="green", brightness=0.85)
                    self.duck.sound("inquire")
                    break
                if step < 7:
                    self.duck.flashlight(True, color="yellow", brightness=0.5)
                    c = self.duck.tof.center_cm
                    if c is not None and c < 22:
                        self.duck.move_sync(vx=-0.18, vy=0.0, vyaw=0.0, duration_s=0.30)
                    self.duck.turn_degrees(-48.0)
                    time.sleep(0.06)

            if det is None:
                self.duck.flashlight(False, color="yellow")
                return {"ok": False, "found": False, "reason": f"YOLO did not see {target}"}

            # Phase 2: SILKY-SMOOTH continuous 20 Hz visual servoing (no deadman stutter / "walking on ice"!)
            # A dedicated 20 Hz heartbeat thread keeps robot.move smoothly fed while YOLO grabs frames!
            cmd_vel = [0.0, 0.0, 0.0]  # [vx, vy, vyaw]
            vel_active = threading.Event()
            vel_stop = threading.Event()

            def _vel_keeper() -> None:
                while not vel_stop.is_set():
                    if vel_active.is_set():
                        vx_k, vy_k, vyaw_k = cmd_vel[0], cmd_vel[1], cmd_vel[2]
                        self.duck.stream_rpc.notify("robot.move", {"vx": vx_k, "vy": vy_k, "vyaw": vyaw_k})
                    time.sleep(0.045)

            vel_thread = threading.Thread(target=_vel_keeper, daemon=True)
            vel_thread.start()

            t_start = time.monotonic()
            arrived = False
            arrived_by_slip = False
            last_x = det.x_norm
            last_bottom_y = det.bottom_y_norm
            last_h = det.h_norm
            max_seen_h = det.h_norm
            max_seen_w = det.w_norm
            last_ahead_m: Optional[float] = det.ahead_m
            last_left_m: Optional[float] = det.left_m
            last_3d_xy: tuple[float, float] = self.duck.odom_xy
            recent_w: list[float] = [det.w_norm]
            recent_h: list[float] = [det.h_norm]
            lost_ticks = 0
            tick_num = 0
            looked_down = False
            max_chase_s = 30.0
            target_ahead_m = 0.15 if action == "kick" else (0.14 if action == "pick_up" else (0.50 if is_person else 0.24))

            try:
                while (time.monotonic() - t_start) < max_chase_s and not abort_evt.is_set() and not self.duck.fallen:
                    tick_num += 1
                    self.duck._mute_mic(0.8)
                    det = _grab_and_find(conf=0.20, floor_filter=True)
                    c_cm = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm

                    # Estimate live remaining 3D distance using last exact floor ray minus odometry travel!
                    traveled_m = math.hypot(self.duck.odom_xy[0] - last_3d_xy[0], self.duck.odom_xy[1] - last_3d_xy[1])
                    est_rem_m = (max(0.0, last_ahead_m - traveled_m) if last_ahead_m is not None else None)

                    if det is None:
                        lost_ticks += 1
                        was_at_toes = (
                            (est_rem_m is not None and est_rem_m <= 0.20)
                            or (looked_down and last_bottom_y >= 0.96 and (max_seen_w >= 0.19 or max_seen_h >= 0.58))
                            or (c_cm is not None and c_cm <= 13)
                        )
                        if action in ("kick", "pick_up") and lost_ticks >= 3 and was_at_toes:
                            logger.info(
                                "YOLO 3D Hunt arrived (slipped below lens: est_rem=%s last_by=%.2f c_cm=%s)",
                                None if est_rem_m is None else round(est_rem_m, 2), last_bottom_y, c_cm,
                            )
                            arrived = True
                            arrived_by_slip = True
                            break
                        if lost_ticks == 2 and not is_person and not looked_down and (max_seen_w >= 0.11 or last_bottom_y >= 0.80):
                            self.duck.head(0.26, 0.40, 0.0, 0.0, alpha=0.55)
                            looked_down = True
                        if lost_ticks >= 10:
                            logger.info("YOLO Hunt lost target after %d ticks (est_rem=%s max_w=%.2f c_cm=%s)", lost_ticks, est_rem_m, max_seen_w, c_cm)
                            break
                        if lost_ticks <= 2:
                            cmd_vel[:] = [0.0, 0.0, 0.0]
                        else:
                            cmd_vel[:] = [0.0, 0.0, 2.05 if last_x < 0.5 else -1.60]
                        vel_active.set()
                        continue

                    lost_ticks = 0
                    last_x = det.x_norm
                    last_bottom_y = det.bottom_y_norm
                    last_h = det.h_norm
                    if det.ahead_m is not None:
                        last_ahead_m = det.ahead_m
                        last_left_m = det.left_m
                        last_3d_xy = self.duck.odom_xy
                        est_rem_m = det.ahead_m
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

                    if tick_num % 2 == 1:
                        logger.info(
                            "YOLO 3D Servo #%d: x=%.2f err=%+.2f ahead=%s left=%s by=%.2f dn=%s ToF=%s",
                            tick_num, det.x_norm, err,
                            None if det.ahead_m is None else f"{det.ahead_m*100:.0f}cm",
                            None if det.left_m is None else f"{det.left_m*100:+.0f}cm",
                            det.bottom_y_norm, looked_down, c_cm,
                        )

                    # Tilt head deep down once object nears ~50cm so ChoCho keeps exact floor contact visible!
                    if not is_person and not looked_down and (
                        (det.ahead_m is not None and det.ahead_m <= 0.55) or det.bottom_y_norm >= 0.84 or med_w >= 0.13
                    ):
                        self.duck.head(0.26, 0.40, 0.0, 0.0, alpha=0.55)
                        looked_down = True
                    elif looked_down and not is_person:
                        self.duck.head(0.26, 0.40, 0.0, 0.0, alpha=0.45)

                    # EXACT 3D Floor-Plane Arrival (Pollen kick_x_m=0.15, kick_y_m=±0.05) + odom/chin fallback!
                    if action in ("kick", "pick_up"):
                        close_by_3d = (
                            est_rem_m is not None
                            and est_rem_m <= (target_ahead_m + 0.06)
                            and (last_left_m is None or abs(last_left_m) <= 0.09)
                        )
                        close_by_tof = (c_cm is not None and c_cm <= 13)
                        clipped_at_chin = (
                            looked_down
                            and det.bottom_y_norm >= 0.99
                            and max_seen_w >= 0.21
                            and (det.w_norm >= 0.24 or det.h_norm < max_seen_h * 0.72)
                        )
                        if (close_by_3d or close_by_tof or clipped_at_chin) and abs(err) <= 0.22:
                            logger.info(
                                "YOLO 3D Hunt ARRIVED for %s! (ahead=%s left=%s x=%.2f by=%.2f ToF=%s)",
                                action,
                                None if est_rem_m is None else f"{est_rem_m*100:.1f}cm",
                                None if last_left_m is None else f"{last_left_m*100:+.1f}cm",
                                det.x_norm, det.bottom_y_norm, c_cm,
                            )
                            arrived = True
                            break
                        if (close_by_3d or close_by_tof or clipped_at_chin) and abs(err) > 0.22:
                            cmd_vel[:] = [0.0, 0.0, 2.05 if err > 0 else -1.60]
                            vel_active.set()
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

                    # Smooth continuous bipedal stride (up to brisk 0.35 m/s across open floor!)
                    if abs(err) >= 0.28:
                        cmd_vel[:] = [0.0, 0.0, 2.05 if err > 0 else -1.60]
                    else:
                        is_near = (est_rem_m is not None and est_rem_m <= 0.48) or (med_w >= 0.12 or det.bottom_y_norm >= 0.88)
                        vx = 0.22 if is_near else 0.35
                        vyaw = max(-1.55, min(2.05, err * (6.2 if err > 0 else 4.2)))
                        cmd_vel[:] = [vx, 0.0, vyaw]
                    vel_active.set()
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
                self.speaker.speak(f"Wait, I lost sight of the {target} before reaching it!")
                return {"ok": False, "found": True, "arrived": False, "target": target}

            # Phase 3: Exact 3D Payoff Stunt!
            traveled_final = math.hypot(self.duck.odom_xy[0] - last_3d_xy[0], self.duck.odom_xy[1] - last_3d_xy[1])
            final_rem_m = max(0.0, last_ahead_m - traveled_final) if last_ahead_m is not None else None

            if action == "kick":
                c_now = self.duck.tof.corridor_cm if self.duck.tof.corridor_cm is not None else self.duck.tof.center_cm
                if c_now is None or c_now > 14:
                    if final_rem_m is not None:
                        gap_m = max(0.0, min(0.14, final_rem_m - 0.15))
                        step_s = (gap_m / 0.16) if gap_m >= 0.025 else 0.0
                    else:
                        step_s = 0.28 if arrived_by_slip else 0.38
                    if step_s >= 0.20:
                        logger.info("Exact 3D final step: rem=%s -> walk %.2fs (ToF=%s)", final_rem_m, step_s, c_now)
                        self.duck.move_sync(vx=0.22, vy=0.0, vyaw=0.0, duration_s=step_s, obstacle_stop_cm=9)
                for _ in range(4):
                    self.duck.head(0.0, 0.0, 0.0, 0.0, alpha=0.5)
                    time.sleep(0.03)
                time.sleep(0.55)
                # Pick foot from exact 3D lateral offset if available, else image x!
                if last_left_m is not None:
                    skill = "kick_left" if last_left_m >= 0.0 else "kick_right"
                else:
                    skill = "kick_left" if last_x <= 0.50 else "kick_right"
                logger.info(
                    "Firing %s (3d_rem=%s 3d_left=%s last_x=%.2f)",
                    skill, final_rem_m, last_left_m, last_x,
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
