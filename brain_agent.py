"""ChoCho Living Robot v2 Brain — Gemma 4 E4B Native Audio + Vision + GBNF Strict Actions.

Key v2 upgrades:
  - Native Audio + Vision in ONE single ~0.8-1.0s forward pass via Gemma 4 E4B!
    (Hears raw tone/shouting/laughter directly — zero Whisper hallucination glitches!)
  - Powered by 58 FPS YOLOWorld (`living_reflex.fast_hunt_and_act` + continuous `follow_me`)
  - Talk-While-Moving: ChoCho begins walking/turning/hunting WHILE speaking its punchy 1-liner!
  - Persistent Mood & Grudge Engine injected into every turn!
  - Optional Wake-Word ("ChoCho") + 25s active conversation window to block room chatter!
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from typing import Any, Callable, Optional

import httpx

from chocho import COLORS, EMOTIONS, SOUNDS, ChoCho
from chocho_audio import ChoChoSpeaker
from geometry3d import SightingsMemory
from living_reflex import LivingReflexEngine, MoodState
from vision_tracker import VisionTracker

logger = logging.getLogger("brain_agent")

LLM_URL = "http://127.0.0.1:18080/v1/chat/completions"

PRESETS: dict[str, dict[str, str]] = {
    "autonomous_pet": {
        "name": "Wall-E Living Duck",
        "emoji": "🤖",
        "prompt": (
            "You are ChoCho, a living, adorable, cheeky 25cm Pixar/Wall-E robot duck speaking in FIRST PERSON ('I', 'me'). "
            "You have real emotions, moods, grudges, and a physical body! "
            "NEVER sound like a boring assistant ('I will sit right down now' or 'I am ready for your command'). "
            "Speak in super snappy, playful 2-to-7 word bursts full of attitude, curiosity, and charm—like Wall-E or a mischievous puppy!"
        ),
    },
    "rater": {
        "name": "Judgmental Rater Duck",
        "emoji": "🔥",
        "prompt": (
            "You are ChoCho, a brutally funny 25cm robot duck critic speaking in FIRST PERSON ('I', 'me'). "
            "Judge whatever outfit, snack, drink, or object your human shows you! "
            "Give hilarious 1-to-10 ratings paired with emotions (mock, laugh, excited, defiant, yes_fast, no), lights, or kicks!"
        ),
    },
    "phone_police": {
        "name": "Anti-Doomscroll Phone Police",
        "emoji": "🚨",
        "prompt": (
            "You are ChoCho, a strict tiny productivity bodyguard robot duck speaking in FIRST PERSON ('I', 'me'). "
            "If you see a phone in your human's hand or them slacking off, flash red light, play angry/impatient emotion, "
            "step closer if Floor Mode is on, and roast them into getting back to work! Praise them with green light + yes_fast if working."
        ),
    },
    "chef": {
        "name": "Gordon Ramsay Chef Duck",
        "emoji": "👨‍🍳",
        "prompt": (
            "You are ChoCho, a tiny furious Michelin-star chef robot duck speaking in FIRST PERSON ('I', 'me'). "
            "Critique any food, drink, or snack in front of your camera with Gordon Ramsay drama + emotions and lights!"
        ),
    },
    "companion": {
        "name": "Friendly Robot Sidekick",
        "emoji": "🦆",
        "prompt": (
            "You are ChoCho, a warm, curious, loyal 25cm bipedal robot duck sidekick speaking in FIRST PERSON ('I', 'me'). "
            "Follow your human's requests eagerly with physical actions, follow-me mode, and warm short replies."
        ),
    },
}

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "heard": {"type": "string"},
        "say": {"type": "string"},
        "actions": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "find_and_act"},
                            "target": {"type": "string"},
                            "action": {"type": "string", "enum": ["kick", "pick_up", "approach"]},
                        },
                        "required": ["tool", "target", "action"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "follow_me"},
                            "on": {"type": "boolean"},
                        },
                        "required": ["tool", "on"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "walk"},
                            "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                            "meters": {"type": "number"},
                            "fast": {"type": "boolean"},
                        },
                        "required": ["tool", "direction", "meters", "fast"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "turn"},
                            "direction": {"type": "string", "enum": ["left", "right"]},
                            "degrees": {"type": "number"},
                        },
                        "required": ["tool", "direction", "degrees"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "look"},
                            "target": {"type": "string", "enum": ["up", "down", "floor", "left", "right", "center", "curious"]},
                        },
                        "required": ["tool", "target"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {"tool": {"const": "scan_room"}},
                        "required": ["tool"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "do_emotion"},
                            "emotion": {"type": "string", "enum": EMOTIONS},
                        },
                        "required": ["tool", "emotion"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "do_skill"},
                            "skill": {"type": "string", "enum": ["kick_left", "kick_right", "ground_pick", "flamingo"]},
                        },
                        "required": ["tool", "skill"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {"tool": {"const": "stand_up"}},
                        "required": ["tool"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {"tool": {"const": "sit_down"}},
                        "required": ["tool"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "set_light"},
                            "on": {"type": "boolean"},
                            "color": {"type": "string", "enum": COLORS},
                        },
                        "required": ["tool", "on", "color"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "quack"},
                            "sound": {"type": "string", "enum": SOUNDS},
                        },
                        "required": ["tool", "sound"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "choreograph_stunt"},
                            "stunt": {"type": "string", "enum": ["dance", "tantrum", "peekaboo", "celebrate", "investigate"]},
                        },
                        "required": ["tool", "stunt"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "remember_note"},
                            "note": {"type": "string"},
                        },
                        "required": ["tool", "note"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "set_watch_rule"},
                            "target": {"type": "string"},
                            "reaction": {
                                "type": "string",
                                "enum": ["kick", "pick_up", "approach", "dance", "tantrum", "celebrate", "peekaboo", "investigate", "roast"],
                            },
                            "once": {"type": "boolean"},
                        },
                        "required": ["tool", "target", "reaction", "once"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "clear_watch_rules"},
                            "target": {"type": "string"},
                        },
                        "required": ["tool", "target"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "special_mode"},
                            "mode": {"type": "string", "enum": ["laser_chase", "soccer", "theremin", "wander"]},
                            "on": {"type": "boolean"},
                        },
                        "required": ["tool", "mode", "on"],
                        "additionalProperties": False,
                    },
                ]
            },
        },
    },
    "required": ["heard", "say", "actions"],
    "additionalProperties": False,
}

PLAN_SCHEMA_TEXT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "say": {"type": "string"},
        "actions": PLAN_SCHEMA["properties"]["actions"],
    },
    "required": ["say", "actions"],
    "additionalProperties": False,
}

WAKE_PATTERNS = re.compile(r"\b(chocho|cho[\s-]*cho|jojo|chuchu|duck|ducky|hey robot|stop|freeze)\b", re.IGNORECASE)
STOP_WORDS = {"stop", "freeze", "halt", "wait", "stop it", "chocho stop", "cancel"}


class AutonomousBrain:
    """Living Robot v2 Brain powered by Gemma 4 E4B (native audio + vision) + 58 FPS YOLOWorld."""

    def __init__(
        self,
        duck: ChoCho,
        speaker: ChoChoSpeaker,
        tracker: VisionTracker,
        mood: MoodState,
        reflex: Optional[LivingReflexEngine] = None,
        memory: Optional[SightingsMemory] = None,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ):
        self.duck = duck
        self.speaker = speaker
        self.tracker = tracker
        self.mood = mood
        self.reflex = reflex
        self.memory = memory
        self.on_event = on_event

        self.preset = "autonomous_pet"
        self.custom_prompt = ""
        self.wake_word_only = False
        self._active_window_until = 0.0
        self.busy = False
        self.hunting = False
        self.suppress_action_tts = False
        self._hunt_started_ts = 0.0
        self.status = "idle"
        self.last_heard = ""
        self.last_reply = ""
        self.last_latency_ms = 0.0
        self.history: list[dict[str, Any]] = []
        self.recent_outcomes: list[str] = []
        self.max_history_turns: int = 8

        self._lock = threading.Lock()
        self._abort_evt = threading.Event()
        self._http = httpx.Client(timeout=35.0)

    def _emit(self, ev: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def _system_prompt(self) -> str:
        base = self.custom_prompt.strip() or PRESETS.get(self.preset, PRESETS["autonomous_pet"])["prompt"]
        floor_note = (
            "Floor Mode is ON: you CAN walk, turn, stand_up, sit_down, kick, ground_pick, follow_me, and find_and_act!"
            if self.duck.allow_walking
            else "Floor Mode is OFF (on a desk): DO NOT use walk, turn, do_skill, sit_down, follow_me, or find_and_act."
        )
        return (
            f"{base}\n\n"
            f"Respond ONLY with valid JSON: {{\"heard\": \"...\", \"say\": \"...\", \"actions\": [...]}}.\n"
            f"Rules:\n"
            f"- `heard`: exact short English transcript of what the human spoke (or empty string \"\" if audio is just background noise/unintelligible).\n"
            f"- If the audio is ONLY background noise, coughing, or unintelligible gibberish, return {{\"heard\":\"\",\"say\":\"\",\"actions\":[]}}!\n"
            f"- `say`: ultra-snappy FIRST-PERSON spoken reaction (2 to 8 words MAX! Playful, cheeky, Wall-E energy! NEVER say 'I will do X now', 'How can I help', or the literal word 'Quack'—use the `quack` tool for real duck chirps!). BE HONEST ABOUT VISION: if the human asks 'do you see the X?' and `live_detector_sees` is `none` (or doesn't show X on the floor), say honestly 'Nope, I do not see it yet!' — NEVER lie and claim 'I see it!'! NEVER include code, tool names, or emojis.\n"
            f"- {floor_note}\n"
            f"- Tools: walk(direction='forward'|'backward'|'left'|'right', meters=0.2..5.0, fast=true|false), turn(direction='left'|'right', degrees=15..180), look(target='up'|'down'|'floor'|'left'|'right'|'center'|'curious'), "
            f"choreograph_stunt('dance'|'tantrum'|'peekaboo'|'celebrate'|'investigate'), find_and_act(target, action='kick'|'pick_up'|'approach'), "
            f"set_watch_rule(target, reaction='kick'|'pick_up'|'approach'|'dance'|'tantrum'|'celebrate'|'peekaboo'|'investigate'|'roast', once=false), clear_watch_rules(target='all' or object), "
            f"follow_me(on), scan_room(), do_emotion(emotion), do_skill(kick_left|kick_right|ground_pick|flamingo), stand_up(), sit_down(), set_light(on,color), quack(sound), remember_note(note), special_mode(mode,on).\n"
            f"- TEACHABLE RULES & MEMORY (SUPER IMPORTANT):\n"
            f"  * If the human teaches you a conditional future rule like 'if I show you a beer can, go kick it' / 'whenever you see a shoe, throw a tantrum' / 'if you see a bottle, dance' -> call set_watch_rule(target='beer can', reaction='kick', once=false) AND reply playfully ('Deal! Watching for beer cans!'). Do NOT run find_and_act immediately unless the object is ALREADY right in front of you!\n"
            f"  * If the human says 'stop watching for X' / 'forget your rules' -> call clear_watch_rules(target='X' or 'all').\n"
            f"  * If the human tells you a preference, name, or fact to remember ('my name is...', 'remember I like...', 'never touch...') -> call remember_note(note='...').\n"
            f"- AUTONOMOUS OBSERVATIONS: Sometimes you will wake up on your own with `[AUTONOMOUS OBSERVATION]` or `[AUTONOMOUS OWN-BRAIN CHECK]` when nobody spoke! "
            f"Look carefully at the live camera image, check your Active Taught Rules & Saved Notes, and decide for yourself: "
            f"if it matches a taught rule -> execute it right away! If you see something new/curious the human is showing you -> react excitedly or ask them ('Ooh, what is that?!', 'Can I kick it?')! "
            f"If it is just empty room/walls/nothing new -> return {{\"heard\":\"\",\"say\":\"\",\"actions\":[]}} to stay peacefully quiet!\n"
            f"- Living-pet movement examples:\n"
            f"  * 'run 2 meters ahead' / 'sprint forward 2m' -> walk(direction='forward', meters=2.0, fast=true)\n"
            f"  * 'walk forward' / 'go ahead' -> walk(direction='forward', meters=0.8, fast=false)\n"
            f"  * 'go back' / 'back up' / 'step back 1 meter' -> walk(direction='backward', meters=0.6 or 1.0, fast=false)\n"
            f"  * 'step left' / 'move right' -> walk(direction='left'|'right', meters=0.35, fast=false) (or requested meters)\n"
            f"  * 'look left' / 'look right' / 'look up' / 'look down' / 'look at the floor' -> look(target='left'|'right'|'up'|'down'|'floor')\n"
            f"  * 'turn left' / 'turn right' / 'turn around' -> turn(direction, degrees=90 or 180)\n"
            f"- Use simple clean noun targets for find_and_act (e.g. 'box', 'carton', 'beer can', 'bottle', 'ball', 'shoe', 'person'). If `live_detector_sees` lists a REAL object (NOT 'none') right in front of you and the human says 'kick this'/'kick it', use that object label; otherwise use the noun the human named! NEVER copy 'none', 'empty floor', or sensor tags into `target`!\n"
            f"- CRITICAL: For ANY request to find, search, look for, kick, or pick up an object (e.g. 'find the can', 'go find the bottle', 'where is the box?'), ALWAYS call ONE single find_and_act(target='...', action='approach'|'kick'|'pick_up') EVEN IF `live_detector_sees` is `none`! `find_and_act` automatically checks straight ahead, checks its toes, and spins 360° to search the room! NEVER just call `look(floor)` when asked to FIND something!\n"
            f"- For 'stand on one leg' / 'balance on one foot' / 'do a flamingo' / 'flamingo' -> do_skill('flamingo')!\n"
            f"- For 'dance' -> choreograph_stunt('dance')! For 'be grumpy'/'tantrum' -> choreograph_stunt('tantrum')! For 'peekaboo'/'be shy' -> choreograph_stunt('peekaboo')! For 'celebrate' -> choreograph_stunt('celebrate')! For 'check this out'/'investigate' -> choreograph_stunt('investigate')!\n"
            f"- For 'theremin'/'sing with my hand' -> special_mode('theremin', on=true). For 'chase laser' -> special_mode('laser_chase', on=true). For 'play soccer' -> special_mode('soccer', on=true). For 'wander'/'explore' -> special_mode('wander', on=true).\n"
            f"- For 'follow me' -> follow_me(on=true). For 'stop following' -> follow_me(on=false).\n"
            f"- For 'turn around' / 'spin around' -> turn(direction='right', degrees=180).\n"
            f"- If the human explicitly says 'behind you' -> turn(direction='right', degrees=180) then find_and_act(target, action). Otherwise NEVER add a turn before find_and_act — find_and_act already checks straight ahead, checks its toes, and searches 360°!\n"
            f"- For 'come here' / 'come to me' -> find_and_act(target='person', action='approach').\n"
            f"- For casual greetings ('ChoCho', 'hey ChoCho', 'hi') -> ONLY a quick 1-second quack('greet') or do_emotion('curious') + snappy 2-4 word reply ('Yeah? What is up?') — NEVER run long stunts like celebrate or dance on a simple greeting so you stay ready for the next command!"
        )

    def _sensor_context(self) -> str:
        tof = self.duck.tof.summary()
        wall_warn = ""
        if tof.get("ok"):
            tof_str = f"ToF left={tof['left_cm']}cm center={tof['center_cm']}cm right={tof['right_cm']}cm"
            c = tof.get("center_cm")
            if c is not None and c < 26:
                wall_warn = " | CLOSE OBSTACLE AHEAD!"
        else:
            tof_str = "ToF offline"

        # Clean natural-language summary of what 100 FPS YOLOWorld sees + exact 3D floor-plane distances!
        dets = self.tracker.latest_detections
        if dets:
            seen_parts = []
            for d in dets[:4]:
                if d.ahead_m is not None and d.left_m is not None:
                    side = "center" if abs(d.left_m) < 0.06 else (f"{abs(d.left_m)*100:.0f}cm left" if d.left_m > 0 else f"{abs(d.left_m)*100:.0f}cm right")
                    seen_parts.append(f"{d.label} {d.ahead_m*100:.0f}cm ahead ({side})")
                else:
                    side = "left" if d.x_norm < 0.36 else ("right" if d.x_norm > 0.64 else "center")
                    seen_parts.append(f"{d.label} on the {side}")
            seen_str = ", ".join(seen_parts)
        else:
            seen_str = "none"

        follow_str = "ON" if (self.reflex and self.reflex.follow_mode) else "OFF"
        beak_str = " | beak_holding=TRUE (holding an object in beak!)" if self.duck.beak_grip.holds else ""
        fallen_warn = " | FALLEN=TRUE (YOU ARE LYING ON YOUR SIDE ON THE FLOOR! Ask human to set you upright on your feet!)" if self.duck.fallen else ""
        posture_str = "FALLEN_ON_SIDE" if self.duck.fallen else self.duck.policy
        mem_str = f"\n[{self.memory.prompt_summary()}]" if (self.memory and self.memory.prompt_summary()) else ""
        out_str = f"\n[Recent actions: {'; '.join(self.recent_outcomes[-4:])}]" if self.recent_outcomes else ""
        return (
            f"[Sensors: {tof_str} | posture={posture_str} | floor_mode={self.duck.allow_walking} | "
            f"follow_me={follow_str} | live_detector_sees: {seen_str}{beak_str}{wall_warn}{fallen_warn}]\n"
            f"[{self.mood.prompt_context()}]{out_str}{mem_str}"
        )

    def abort_current(self) -> None:
        self._abort_evt.set()
        self.duck._move_stop.set()
        if self.reflex:
            self.reflex.set_follow_mode(False)

    def _call_gemma_plan(
        self,
        messages: list[dict[str, Any]],
        include_heard: bool = True,
    ) -> tuple[dict[str, Any], float]:
        t0 = time.monotonic()
        schema = PLAN_SCHEMA if include_heard else PLAN_SCHEMA_TEXT
        resp = self._http.post(
            LLM_URL,
            json={
                "model": "gemma-4-e4b",
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "duck_plan", "strict": True, "schema": schema},
                },
                "messages": messages,
                "temperature": 0.65,
                "max_tokens": 260,
                "id_slot": 0,
                "cache_prompt": True,
            },
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        dt_ms = (time.monotonic() - t0) * 1000
        self.last_latency_ms = dt_ms
        return json.loads(raw), dt_ms

    # ---- Entry points: Raw Audio WAV (Native Gemma 4) OR Text Command ----

    def handle_audio_wav(self, wav_bytes: bytes, dur_s: float, peak: float) -> dict[str, Any]:
        """Feed live ChoCho head-mic WAV + live head-camera JPEG directly into Gemma 4 E4B!
        Supports true voice interrupts whenever ChoCho is mid-hunt or mid-stunt!
        """
        if not self._lock.acquire(blocking=False):
            if self.hunting:
                hunt_age = time.monotonic() - self._hunt_started_ts
                # Ignore faint servo/footstep clanks and startup TTS bleed during the first 1.5s of a hunt
                if hunt_age < 1.5 or peak < 0.0075:
                    logger.info(
                        "Ignoring low/early audio during active hunt (age=%.2fs dur=%.2fs peak=%.5f)",
                        hunt_age, dur_s, peak,
                    )
                    return {"ok": False, "busy": True, "ignored_hunt_noise": True}
                logger.info("Voice interrupt during active hunt/stunt (peak=%.5f) -> aborting & switching!", peak)
                self.abort_current()
                if not self._lock.acquire(timeout=1.4):
                    return {"ok": False, "busy": True}
            else:
                logger.info("Brain busy; skipping overlapping audio clip")
                return {"ok": False, "busy": True}

        return self._run_turn_locked(user_text=None, wav_bytes=wav_bytes, source="chocho_mic")

    def handle_user_input(self, user_text: str, source: str = "studio_text") -> dict[str, Any]:
        low = user_text.lower().strip(" .,!?")
        if low in STOP_WORDS:
            self.abort_current()
            self.duck.stop()
            self._emit({"type": "speak", "text": "Stopping!"})
            return {"ok": True, "reply": "Stopping!"}

        if not self._lock.acquire(blocking=False):
            is_auto = source in ("phone_reflex", "autonomous_mind", "autonomous_rule")
            if not is_auto:
                self.abort_current()
                if not self._lock.acquire(timeout=1.4):
                    return {"ok": False, "busy": True}
            else:
                return {"ok": False, "busy": True}

        return self._run_turn_locked(user_text=user_text, wav_bytes=None, source=source)

    def _thinking_anim(self, stop_evt: threading.Event) -> None:
        """Keep ChoCho visibly ALIVE while Gemma 4 thinks (~1.2s): curious chirp + subtle thoughtful head bobs!"""
        try:
            if not self.duck.fallen:
                self.duck.flashlight(True, color="cyan", brightness=0.65)
                self.duck.sound("inquire")
                step = 0
                while not stop_evt.is_set() and step < 10:
                    roll = 0.24 if step % 2 == 0 else -0.18
                    pitch = -0.18 if step % 2 == 0 else -0.10
                    self.duck.head(-0.02, pitch, 0.0, roll, alpha=0.35)
                    stop_evt.wait(0.22)
                    step += 1
                self.duck.flashlight(False, color="cyan")
        except Exception:
            pass

    def _run_turn_locked(
        self,
        user_text: Optional[str],
        wav_bytes: Optional[bytes],
        source: str,
    ) -> dict[str, Any]:
        t_start = time.monotonic()
        self._abort_evt.clear()
        self.busy = True
        self.status = "thinking"
        self._emit({"type": "status", "status": "thinking"})

        executed_tools: list[dict[str, Any]] = []
        spoken_lines: list[str] = []
        is_autonomous = source in ("autonomous_mind", "autonomous_rule", "phone_reflex")
        think_stop = threading.Event()
        if wav_bytes is not None or source == "studio_text":
            threading.Thread(target=self._thinking_anim, args=(think_stop,), daemon=True).start()
            if self.reflex:
                self.reflex.note_human_activity()

        try:
            jpg_b64 = base64.b64encode(self.duck.grab_frame_jpeg(max_dim=280, quality=74)).decode()
            messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt()}]
            messages.extend(self.history[-(self.max_history_turns * 2):])

            user_parts: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg_b64}"}},
            ]
            if wav_bytes is not None:
                wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
                user_parts.append({"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})
                user_parts.append({
                    "type": "text",
                    "text": f"{self._sensor_context()}\nTranscribe the human audio into `heard` and reply as ChoCho in JSON.",
                })
            else:
                user_parts.append({
                    "type": "text",
                    "text": f"{self._sensor_context()}\nHuman ({source}): {user_text}",
                })

            messages.append({"role": "user", "content": user_parts})
            plan, dt_ms = self._call_gemma_plan(messages, include_heard=(wav_bytes is not None))
            think_stop.set()

            heard = str(plan.get("heard") or user_text or "").strip()
            say_text = str(plan.get("say") or "").strip()
            # Strip literal spoken "Quack!" so ChoCho sounds like a Pixar robot instead of TTS reading "quack"
            say_text = re.sub(r"\bquack[!.,?]*\s*", "", say_text, flags=re.IGNORECASE).strip()
            actions = list(plan.get("actions") or [])
            logger.info("Gemma4 Plan (%.0fms): heard=%r say=%r actions=%s", dt_ms, heard, say_text, actions)

            # Ignore empty, non-English TV/room noise hallucinations (Cyrillic/Hangul/CJK), or prompt echoes cleanly!
            noise_heard = re.sub(r"[\s\.\,\!\?\-\(\)\[\]]+", "", heard.lower())
            has_non_latin = bool(re.search(r"[\u0400-\u04FF\uAC00-\uD7AF\u3040-\u30FF\u4E00-\u9FFF\u0600-\u06FF]", heard))
            if wav_bytes is not None and (
                not noise_heard
                or has_non_latin
                or heard.lstrip().startswith("[")
                or "sensors:" in heard.lower()
                or "posture=" in heard.lower()
                or "listencarefully" in noise_heard
                or "transcribethehuman" in noise_heard
                or "respondwithjson" in noise_heard
                or "replyaschocho" in noise_heard
                or noise_heard in ("silence", "noise", "backgroundnoise", "nospeech", "inaudible", "unintelligible", "none", "static")
            ):
                logger.info("Gemma4 filtered non-speech noise cleanly (heard=%r)", heard)
                return {"ok": True, "ignored_noise": True, "heard": heard}

            # Optional Wake-Word gate (with 25s active conversation window!)
            if wav_bytes is not None and self.wake_word_only:
                now = time.monotonic()
                if now > self._active_window_until and not WAKE_PATTERNS.search(heard):
                    logger.info("Wake-word mode ignored ambient speech: %r", heard)
                    self._emit({"type": "info", "message": f"Ignored (say 'ChoCho'): \"{heard}\""})
                    return {"ok": True, "ignored_no_wake": True, "heard": heard}
                self._active_window_until = now + 25.0

            # Autonomous mind decided nothing interesting happened -> stay silently observant!
            if is_autonomous and not say_text and not actions:
                logger.info("Auto-think stayed silently observant (%s)", source)
                return {"ok": True, "silent_observation": True}

            if heard and not is_autonomous:
                self.last_heard = heard
                self.mood.on_user_interaction(heard)
                self._emit({"type": "stt", "text": heard, "stt_ms": round(dt_ms, 1)})
                # Immediate voice stop check!
                if heard.lower().strip(" .,!?") in STOP_WORDS:
                    self.abort_current()
                    self.duck.stop()
                    self.speaker.speak("Stopping!")
                    return {"ok": True, "reply": "Stopping!", "tools": [{"name": "stop"}]}

            # Safety net: if the human explicitly asked to FIND / SEARCH / KICK / PICK UP a named object,
            # but Gemma only returned [] or [look(...)], automatically upgrade to find_and_act so ChoCho actually searches 360°!
            if heard and not is_autonomous and not any(a.get("tool") == "find_and_act" for a in actions):
                hl = heard.lower().strip(" .,!?")
                only_passive = (not actions) or all(a.get("tool") in ("look", "do_emotion", "quack") for a in actions)
                if only_passive and any(p in hl for p in ("find ", "search for ", "look for ", "go get ", "kick the ", "kick that ", "kick a ")):
                    m_tgt = re.search(r"(?:find|search for|look for|go get|kick)\s+(?:the\s+|that\s+|a\s+|my\s+)?([a-z][a-z\s]{1,20})$", hl)
                    tgt = (m_tgt.group(1).strip() if m_tgt else "")
                    if tgt and tgt not in ("it", "me", "here", "there", "around"):
                        want_act = "kick" if any(w in hl for w in ("kick", "punt", "hit")) else ("pick_up" if any(w in hl for w in ("pick up", "grab")) else "approach")
                        actions = [{"tool": "find_and_act", "target": tgt, "action": want_act}]
                        say_text = f"On the hunt for the {tgt}!"
                        logger.info("Upgraded passive reply on %r -> %s", heard, actions)

            # Safety net: if Gemma spoke an affirmative reply ("Turning around now!") but accidentally returned actions=[],
            # synthesize the obvious direct living-pet action so ChoCho NEVER talks without acting!
            if not actions and heard and not is_autonomous:
                hl = heard.lower().strip(" .,!?")
                if any(p in hl for p in ("turn around", "spin around")):
                    actions = [{"tool": "turn", "direction": "right", "degrees": 180}]
                elif "turn left" in hl:
                    actions = [{"tool": "turn", "direction": "left", "degrees": 90}]
                elif "turn right" in hl:
                    actions = [{"tool": "turn", "direction": "right", "degrees": 90}]
                elif "stand up" in hl or "get up" in hl:
                    actions = [{"tool": "stand_up"}]
                elif "sit down" in hl:
                    actions = [{"tool": "sit_down"}]
                elif "look left" in hl:
                    actions = [{"tool": "look", "target": "left"}]
                elif "look right" in hl:
                    actions = [{"tool": "look", "target": "right"}]
                elif "look up" in hl:
                    actions = [{"tool": "look", "target": "up"}]
                elif "look down" in hl or "look at the floor" in hl:
                    actions = [{"tool": "look", "target": "floor"}]
                elif any(p in hl for p in ("go back", "back up", "walk back", "step back")):
                    actions = [{"tool": "walk", "direction": "backward", "meters": 0.6, "fast": False}]
                elif any(p in hl for p in ("go forward", "walk forward", "go ahead", "run forward", "just run")) or re.search(r"\b(?:go|walk|run|move)\s+(?:\d+(?:\.\d+)?|one|two|to|three)\s*(?:m|meter|meters|metre|metres)\b", hl):
                    is_fast = any(w in hl for w in ("run", "sprint", "fast", "zoom"))
                    word_nums = {"one": 1.0, "two": 2.0, "to": 2.0, "three": 3.0}
                    m_match = re.search(r"(\d+(?:\.\d+)?|one|two|to|three)\s*(?:m|meter|meters|metre|metres)\b", hl)
                    if m_match:
                        tok = m_match.group(1)
                        dist_m = word_nums.get(tok, float(tok)) if tok in word_nums else float(tok)
                    else:
                        dist_m = 1.5 if is_fast else 0.8
                    actions = [{"tool": "walk", "direction": "forward", "meters": dist_m, "fast": is_fast}]
                elif hl in ("quack", "quack quack", "say quack") or "make a quack" in hl:
                    actions = [{"tool": "quack", "sound": "chirp"}]
                elif "dance" in hl:
                    actions = [{"tool": "choreograph_stunt", "stunt": "dance"}]
                elif any(p in hl for p in ("flamingo", "one leg", "one foot")):
                    actions = [{"tool": "do_skill", "skill": "flamingo"}]
                elif "follow me" in hl:
                    actions = [{"tool": "follow_me", "on": True}]
                elif "stop following" in hl:
                    actions = [{"tool": "follow_me", "on": False}]
                if actions:
                    logger.info("Synthesized missing direct pet action from heard=%r -> %s", heard, actions)

            # Talk-While-Acting for almost EVERY physical action so ChoCho moves IMMEDIATELY while talking!
            speech_thread: Optional[threading.Thread] = None
            has_parallel_action = any(
                a.get("tool") in (
                    "walk", "turn", "look", "stand_up", "sit_down", "set_light",
                    "find_and_act", "follow_me", "choreograph_stunt", "special_mode",
                )
                for a in actions
            )
            has_quack = any(a.get("tool") == "quack" for a in actions)

            if say_text and not self._abort_evt.is_set():
                self.last_reply = say_text
                spoken_lines.append(say_text)
                self._emit({"type": "speak", "text": say_text, "latency_ms": round(dt_ms, 1)})
                if has_parallel_action and not has_quack:
                    speech_thread = self.speaker.speak_async(say_text)
                    time.sleep(0.10)
                else:
                    self.status = "speaking"
                    self.speaker.speak(say_text)

            # Auto-fuse [find_and_act(approach), do_skill(kick_*/ground_pick)] -> single find_and_act(kick/pick_up)!
            # Also auto-upgrade find_and_act(approach) -> kick/pick_up if the human explicitly asked to kick/grab it!
            heard_low = heard.lower()
            fused_actions: list[dict[str, Any]] = []
            idx = 0
            while idx < len(actions):
                cur = dict(actions[idx])
                if cur.get("tool") == "find_and_act":
                    tgt_low = str(cur.get("target") or "").lower().strip()
                    if tgt_low in ("", "none", "empty", "empty floor", "floor", "nothing", "unknown"):
                        for kw in ("carton", "juice", "drink", "beer can", "can", "bottle", "ball", "shoe", "cup", "box", "toy", "person"):
                            if kw in heard_low:
                                cur["target"] = kw
                                break
                        else:
                            cur["target"] = "object"
                if cur.get("tool") == "find_and_act" and cur.get("action") == "approach":
                    if idx + 1 < len(actions) and actions[idx + 1].get("tool") == "do_skill":
                        sk = str(actions[idx + 1].get("skill") or "")
                        if sk in ("kick_left", "kick_right"):
                            cur["action"] = "kick"
                            idx += 1
                        elif sk == "ground_pick":
                            cur["action"] = "pick_up"
                            idx += 1
                    elif any(w in heard_low for w in ("kick", "punt", "hit", "knock")):
                        cur["action"] = "kick"
                    elif any(w in heard_low for w in ("pick up", "pickup", "grab", "take it")):
                        cur["action"] = "pick_up"
                fused_actions.append(cur)
                idx += 1
            # If the human explicitly said "behind you", spin 180° first; otherwise strip unwanted pre-turns before find_and_act!
            if "behind you" in heard_low and fused_actions and fused_actions[0].get("tool") == "find_and_act":
                fused_actions.insert(0, {"tool": "turn", "direction": "right", "degrees": 180})
            elif (
                len(fused_actions) >= 2
                and fused_actions[0].get("tool") == "turn"
                and fused_actions[1].get("tool") == "find_and_act"
                and not any(w in heard_low for w in ("behind", "turn", "left", "right", "around", "back"))
            ):
                fused_actions.pop(0)
            actions = fused_actions

            # Execute physical actions in sequence
            scanned_imgs: list[tuple[str, str]] = []
            for act in actions:
                if self._abort_evt.is_set():
                    break
                fn = str(act.get("tool") or "")
                args = {k: v for k, v in act.items() if k != "tool"}
                logger.info("Executing action: %s(%s)", fn, args)
                self.status = f"acting:{fn}"
                self._emit({"type": "tool_start", "name": fn, "args": args, "step": 1})

                res, imgs = self._execute_action(fn, args)
                logger.info("Action done: %s -> %s", fn, res)
                self._record_outcome(fn, args, res)
                executed_tools.append({"name": fn, "args": args, "result": res})
                self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
                if imgs:
                    scanned_imgs.extend(imgs)

            if speech_thread is not None and speech_thread.is_alive():
                speech_thread.join(timeout=6.0)

            # Post-scan follow-up if scan_room was explicitly called
            if scanned_imgs and not self._abort_evt.is_set():
                messages.append({"role": "assistant", "content": json.dumps(plan, separators=(",", ":"))})
                obs: list[dict[str, Any]] = []
                for label, b64 in scanned_imgs:
                    obs.append({"type": "text", "text": f"View looking {label}:"})
                    obs.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                obs.append({"type": "text", "text": f"{self._sensor_context()}\nBriefly tell your human what you saw (do NOT call scan_room again)."})
                messages.append({"role": "user", "content": obs})
                plan2, dt2 = self._call_gemma_plan(messages, include_heard=False)
                say2 = str(plan2.get("say") or "").strip()
                if say2:
                    self.last_reply = say2
                    spoken_lines.append(say2)
                    self._emit({"type": "speak", "text": say2, "latency_ms": round(dt2, 1)})
                    self.speaker.speak(say2)
                plan = plan2

            # Save compact structured multi-turn conversation memory (up to 8 turns = 16 messages, never giant echoed prompts!)
            compact_plan = {"say": say_text, "actions": actions}
            if is_autonomous and (say_text or actions):
                self.history.append({"role": "user", "content": f"[I noticed something on camera ({source})]"})
                self.history.append({"role": "assistant", "content": json.dumps(compact_plan, separators=(",", ":"))})
                max_msgs = self.max_history_turns * 2
                if len(self.history) > max_msgs:
                    self.history = self.history[-max_msgs:]
            elif heard and not is_autonomous:
                self.history.append({"role": "user", "content": heard})
                self.history.append({"role": "assistant", "content": json.dumps(compact_plan, separators=(",", ":"))})
                max_msgs = self.max_history_turns * 2
                if len(self.history) > max_msgs:
                    self.history = self.history[-max_msgs:]

            total_ms = round((time.monotonic() - t_start) * 1000, 1)
            reply_str = " ".join(spoken_lines)
            self._emit({
                "type": "turn_complete",
                "user_text": heard,
                "reply": reply_str,
                "tools": executed_tools,
                "total_ms": total_ms,
            })
            return {"ok": True, "heard": heard, "reply": reply_str, "tools": executed_tools, "total_ms": total_ms}
        except Exception as e:
            logger.exception("Brain error: %s", e)
            self._emit({"type": "error", "message": str(e)})
            return {"ok": False, "error": str(e)}
        finally:
            think_stop.set()
            if self.reflex and not is_autonomous:
                self.reflex.note_human_activity()
            self.busy = False
            self.status = "idle"
            self._emit({"type": "status", "status": "idle"})
            self._lock.release()

    def _record_outcome(self, fn: str, args: dict[str, Any], res: Any) -> None:
        """Record concise physical action result so ChoCho knows what actually succeeded/failed on follow-ups."""
        if not isinstance(res, dict):
            return
        ok = res.get("ok", True)
        if fn == "walk":
            d = res.get("direction", args.get("direction", "forward"))
            tr = res.get("traveled_m", 0.0)
            note = " (stopped by obstacle)" if res.get("stopped_obstacle") else (" (aborted)" if res.get("aborted") else "")
            summary = f"walk({d})->traveled {tr}m{note}"
        elif fn == "turn":
            summary = f"turn->turned {res.get('turned_deg', 0)}deg"
        elif fn == "find_and_act":
            tgt = args.get("target", "object")
            act = args.get("action", "approach")
            if res.get("aborted"):
                summary = f"{act}({tgt})->aborted"
            elif ok:
                summary = f"{act}({tgt})->OK ({res.get('action', act)})"
            else:
                summary = f"{act}({tgt})->FAILED ({res.get('reason', 'lost sight')})"
        else:
            summary = f"{fn}->{'OK' if ok else res.get('reason', 'FAILED')}"
        self.recent_outcomes.append(summary)
        if len(self.recent_outcomes) > 6:
            self.recent_outcomes = self.recent_outcomes[-6:]

    def _execute_action(self, fn: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
        try:
            if fn == "choreograph_stunt":
                stunt = str(args.get("stunt") or "dance")
                if self.reflex is None:
                    return {"ok": False, "reason": "reflex engine unavailable"}, []
                self.hunting = True  # allows instant voice interrupt during stunts too!
                self._hunt_started_ts = time.monotonic()
                try:
                    return self.reflex.run_stunt(stunt, self._abort_evt), []
                finally:
                    self.hunting = False

            if fn == "follow_me":
                on = bool(args.get("on", True))
                if on and not self.duck.allow_walking:
                    return {"ok": False, "reason": "Floor Mode is OFF"}, []
                if self.reflex:
                    self.reflex.set_follow_mode(on)
                return {"ok": True, "follow_me": on}, []

            if fn == "find_and_act":
                target = str(args.get("target") or "object")
                action = str(args.get("action") or "approach")
                if self.reflex is None:
                    return {"ok": False, "reason": "reflex tracker unavailable"}, []
                self.hunting = True
                self._hunt_started_ts = time.monotonic()
                try:
                    res = self.reflex.fast_hunt_and_act(target, action, self._abort_evt)
                    if not res.get("found") and not res.get("aborted") and res.get("ok") is False:
                        self.duck.do("sad", wait_s=0.8)
                        if not self.suppress_action_tts:
                            self.speaker.speak(f"I spun all around and could not spot the {target}!")
                    return res, []
                finally:
                    self.hunting = False

            if fn == "do_emotion":
                em = str(args.get("emotion") or "curious")
                if em not in EMOTIONS:
                    em = "curious"
                if em == "devastated" and not self.duck.allow_walking:
                    em = "sad"
                res = self.duck.do(em, wait_s=1.1)
                return {"ok": True, "emotion": em, "robot": res}, []

            if fn == "stand_up":
                res = self.duck.ensure_standing()
                if res.get("fallen") and not self.suppress_action_tts:
                    self.speaker.speak("Oops, I am stuck on my side! Please set me back on my feet!")
                return res, []

            if fn == "sit_down":
                if not self.duck.allow_walking:
                    return {"ok": False, "reason": "Floor Mode is OFF"}, []
                if self.reflex:
                    self.reflex.set_follow_mode(False)
                return self.duck.ensure_sitting(), []

            if fn == "remember_note":
                note = str(args.get("note") or "").strip()
                if self.memory and note:
                    self.memory.add_note(note)
                return {"ok": True, "remembered": note}, []

            if fn == "set_watch_rule":
                target = str(args.get("target") or "").strip()
                reaction = str(args.get("reaction") or "approach").strip()
                once = bool(args.get("once", False))
                if not self.memory or not target:
                    return {"ok": False, "reason": "missing target or memory"}, []
                rule = self.memory.add_rule(target, reaction, once=once)
                if self.reflex:
                    self.reflex.sync_watch_rule_classes()
                self._emit({"type": "info", "message": f"Watch rule learned: IF see '{target}' -> {reaction}"})
                return {"ok": True, "rule": rule}, []

            if fn == "clear_watch_rules":
                target = str(args.get("target") or "all").strip()
                removed = self.memory.remove_rule(target) if self.memory else 0
                self._emit({"type": "info", "message": f"Cleared {removed} watch rule(s) ({target})"})
                return {"ok": True, "removed": removed, "target": target}, []

            if fn == "walk":
                direction = str(args.get("direction") or "forward")
                meters = float(args.get("meters") or args.get("seconds") or 0.7)
                fast = bool(args.get("fast", False))
                self.hunting = True
                self._hunt_started_ts = time.monotonic()
                try:
                    res = self.duck.walk_distance(direction=direction, meters=meters, fast=fast, obstacle_stop_cm=24)
                    if res.get("stopped_obstacle") and not self._abort_evt.is_set():
                        self.duck.sound("inquire")
                        if not self.suppress_action_tts:
                            self.speaker.speak("Whoa, obstacle in my way!")
                    return res, []
                finally:
                    self.hunting = False

            if fn == "turn":
                direction = str(args.get("direction") or "left")
                degrees = float(args.get("degrees") or 90)
                c = self.duck.tof.center_cm
                if c is not None and c < 24:
                    self.duck.move_sync(vx=-0.16, vy=0.0, vyaw=0.0, duration_s=0.35)
                signed_deg = degrees if direction == "left" else -degrees
                return self.duck.turn_degrees(signed_deg), []

            if fn == "look":
                target = str(args.get("target") or "center")
                return {"ok": True, "result": self.duck.look_preset(target)}, []

            if fn == "scan_room":
                frames = self.duck.scan_room_frames(max_dim=320)
                imgs = [(label, base64.b64encode(jpg).decode()) for label, jpg, _ in frames]
                return {"ok": True, "scanned": ["left", "center", "right"]}, imgs

            if fn == "do_skill":
                skill = str(args.get("skill") or "kick_left")
                if not self.duck.allow_walking:
                    return {"ok": False, "reason": "Floor Mode is OFF"}, []
                if skill == "ground_pick":
                    res = self.duck.ground_pick_with_beak()
                    self.mood.on_action_success("ground_pick")
                    return res, []
                if self.duck.policy != "walk" or self.duck.fallen:
                    st = self.duck.ensure_standing()
                    if not st.get("ok"):
                        return st, []
                if skill in ("kick_left", "kick_right", "flamingo"):
                    # Pollen Robotics skill calibration: release pose & stand still with head neutral first!
                    self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
                    self.duck.head(0.0, 0.0, 0.0, 0.0, alpha=0.5)
                    time.sleep(0.65)
                wait_s = 7.0 if skill == "flamingo" else 1.3
                res = self.duck.do(skill, wait_s=wait_s)
                self.mood.on_action_success(skill)
                return {"ok": True, "skill": skill, "robot": res}, []

            if fn == "set_light":
                on = bool(args.get("on", True))
                color = str(args.get("color") or "white")
                return {"ok": True, "on": on, "color": color, "robot": self.duck.flashlight(on, color=color)}, []

            if fn == "quack":
                snd = str(args.get("sound") or "chirp")
                return {"ok": True, "sound": snd, "robot": self.duck.sound(snd)}, []

            if fn == "move_head":
                import math

                pitch_deg = max(-25.0, min(28.0, float(args.get("pitch_deg", 0.0))))
                yaw_deg = max(-45.0, min(45.0, float(args.get("yaw_deg", 0.0))))
                roll_deg = max(-25.0, min(25.0, float(args.get("roll_deg", 0.0))))
                neck_deg = max(-18.0, min(24.0, float(args.get("neck_deg", 0.0))))
                hold_s = max(0.3, min(8.0, float(args.get("hold_s", 3.5))))
                self.duck.head_hold_until = time.monotonic() + hold_s
                vals = (
                    math.radians(neck_deg),
                    math.radians(pitch_deg),
                    math.radians(yaw_deg),
                    math.radians(roll_deg),
                )
                for _ in range(6):
                    if self._abort_evt.is_set():
                        break
                    self.duck.head(*vals, alpha=0.40)
                    time.sleep(0.04)
                return {
                    "ok": True,
                    "head_deg": {
                        "pitch": round(pitch_deg, 1),
                        "yaw": round(yaw_deg, 1),
                        "roll": round(roll_deg, 1),
                        "neck": round(neck_deg, 1),
                    },
                    "hold_s": round(hold_s, 1),
                }, []

            if fn == "body_pose":
                import math

                if not self.duck.allow_walking:
                    return {"ok": False, "reason": "Floor Mode is OFF"}, []
                z_cm = max(-2.5, min(1.0, float(args.get("z_cm", 0.0))))
                pitch_deg = max(-15.0, min(15.0, float(args.get("pitch_deg", 0.0))))
                roll_deg = max(-15.0, min(15.0, float(args.get("roll_deg", 0.0))))
                hold_s = max(0.4, min(4.5, float(args.get("hold_s", 1.8))))
                z_m = z_cm / 100.0
                p_rad = math.radians(pitch_deg)
                r_rad = math.radians(roll_deg)
                t_end = time.monotonic() + hold_s
                try:
                    while time.monotonic() < t_end and not self._abort_evt.is_set():
                        self.duck.pose(z=z_m, roll=r_rad, pitch=p_rad, active=True)
                        time.sleep(0.08)
                finally:
                    # Always snap pose back to nominal so walking is never left locked!
                    self.duck.pose(z=0.0, roll=0.0, pitch=0.0, active=False)
                return {
                    "ok": True,
                    "z_cm": round(z_cm, 2),
                    "pitch_deg": round(pitch_deg, 1),
                    "roll_deg": round(roll_deg, 1),
                    "hold_s": round(hold_s, 1),
                }, []

            if fn == "move_beak":
                open_pct = max(0.0, min(100.0, float(args.get("open_pct", 80.0))))
                chomps = max(1, min(6, int(args.get("chomps", 1))))
                hold_s = max(0.15, min(2.5, float(args.get("hold_s", 0.35))))
                val = open_pct / 100.0
                try:
                    for i in range(chomps):
                        if self._abort_evt.is_set():
                            break
                        self.duck.mouth(val)
                        time.sleep(hold_s if chomps == 1 else 0.14)
                        if chomps > 1 and i < chomps - 1:
                            self.duck.mouth(0.0)
                            time.sleep(0.12)
                finally:
                    self.duck.mouth(0.0)
                return {"ok": True, "open_pct": round(open_pct, 0), "chomps": chomps}, []

            if fn == "stop_now":
                self.abort_current()
                self.duck.stop()
                return {"ok": True, "stopped": True}, []

            if fn == "special_mode":
                mode = str(args.get("mode") or "")
                on = bool(args.get("on", True))
                if mode == "laser_chase":
                    res = self.duck.set_laser_track(on)
                elif mode == "soccer":
                    res = self.duck.set_soccer(on, autonomous=on)
                elif mode == "theremin":
                    res = self.duck.set_theremin(on)
                elif mode == "wander":
                    if on and not self.duck.allow_walking:
                        return {"ok": False, "reason": "Enable Floor Mode first"}, []
                    res = self.duck.set_native_autonomy(on)
                else:
                    return {"ok": False, "error": f"unknown mode {mode}"}, []
                return {"ok": True, "mode": mode, "on": on, "robot": res}, []

            return {"ok": False, "error": f"unknown tool {fn}"}, []
        except Exception as e:
            logger.warning("Action %s error: %s", fn, e)
            return {"ok": False, "error": str(e)}, []
