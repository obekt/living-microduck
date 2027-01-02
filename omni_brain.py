"""ChoCho Living Robot — MiniCPM-o 5.5 True Full-Duplex Omni Pet Brain.

Connects to `llama-omni-server` (`ws://<host>:19095/backend`) in FC full-duplex mode:
  - Continuously streams 1 Hz live head-camera frames (`640x360`) + 16 kHz float32 mic audio
  - Injects live ToF / YOLOWorld 3D detections, fallen/pickup alerts, and Studio text via `input.standalone_event`
  - Streams native 24 kHz MiniCPM-o 5.5 voice (or optional Kokoro `am_puck` voice) with beak lip-sync
  - Dispatches both high-level RL/YOLO skills AND free-form unscripted embodied pet primitives
    (`move_head`, `body_pose`, `move_beak`, `set_light`, `quack`, `stop_now`) asynchronously so
    ChoCho keeps watching, listening, improvising, and responding to mid-action barge-in!
"""

from __future__ import annotations

import asyncio
import base64
import collections
import io
import json
import logging
import os
import queue
import threading
import time
import wave
from typing import Any, Callable, Optional

import httpx
import numpy as np
import websockets
from PIL import Image

from brain_agent import PRESETS, AutonomousBrain
from chocho import COLORS, EMOTIONS, SOUNDS, ChoCho
from chocho_audio import ChoChoSpeaker
from geometry3d import SightingsMemory
from living_reflex import LivingReflexEngine, MoodState
from vision_tracker import VisionTracker

logger = logging.getLogger("omni_brain")

DEFAULT_OMNI_URL = "ws://127.0.0.1:19095/backend"
SAMPLE_RATE_IN = 16000
UNIT_SAMPLES = 16000  # Exact 1.0 s float32 LE PCM per full-duplex unit
KV_ROTATE_THRESHOLD = int(os.environ.get("MINICPM_KV_ROTATE", "7600"))  # Rotate proactively during idle gaps before context_full

# Tools that execute immediately without waiting for (or aborting) a body walk/hunt
INSTANT_TOOLS = {
    "set_light",
    "quack",
    "move_head",
    "move_beak",
    "set_watch_rule",
    "clear_watch_rules",
    "remember_note",
    "follow_me",
    "special_mode",
}


def normalize_omni_urls(url: str) -> tuple[str, str]:
    """Return (ws_backend_url, http_health_url) from any ws:// or http:// base URL."""
    raw = (url or DEFAULT_OMNI_URL).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_OMNI_URL
    if raw.startswith("ws://"):
        http_base = "http://" + raw[5:]
        ws_base = raw
    elif raw.startswith("wss://"):
        http_base = "https://" + raw[6:]
        ws_base = raw
    elif raw.startswith("http://"):
        http_base = raw
        ws_base = "ws://" + raw[7:]
    elif raw.startswith("https://"):
        http_base = raw
        ws_base = "wss://" + raw[8:]
    else:
        http_base = "http://" + raw
        ws_base = "ws://" + raw

    if ws_base.endswith("/backend"):
        http_root = http_base[: -len("/backend")]
        ws_backend = ws_base
    else:
        http_root = http_base
        ws_backend = ws_base + "/backend"
    return ws_backend, http_root + "/health"


def build_omni_tools(allow_walking: bool = True) -> list[dict[str, Any]]:
    """Compact embodied pet toolset: high-level skills + unscripted expressive primitives."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "move_head",
                "description": "Tilt/turn head freely (curious tilt, peek, look up/down/sideways).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pitch_deg": {"type": "number", "description": "-25 up..28 down"},
                        "yaw_deg": {"type": "number", "description": "-45 right..45 left"},
                        "roll_deg": {"type": "number", "description": "-25..25 tilt"},
                        "neck_deg": {"type": "number", "description": "-18..24"},
                        "hold_s": {"type": "number"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "move_beak",
                "description": "Open, yawn, or chomp beak expressively.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "open_pct": {"type": "number"},
                        "chomps": {"type": "integer"},
                        "hold_s": {"type": "number"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "quack",
                "description": "Make a duck sound.",
                "parameters": {
                    "type": "object",
                    "properties": {"sound": {"type": "string", "enum": list(SOUNDS)}},
                    "required": ["sound"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_light",
                "description": "Set face LED light color.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "on": {"type": "boolean"},
                        "color": {"type": "string", "enum": list(COLORS)},
                    },
                    "required": ["on", "color"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "do_emotion",
                "description": "Play an expressive robot animation.",
                "parameters": {
                    "type": "object",
                    "properties": {"emotion": {"type": "string", "enum": list(EMOTIONS)}},
                    "required": ["emotion"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stop_now",
                "description": "Immediately stop all movement/actions.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_watch_rule",
                "description": "Save rule: whenever target appears, run reaction.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "reaction": {
                            "type": "string",
                            "enum": ["kick", "pick_up", "approach", "dance", "tantrum", "celebrate", "peekaboo", "investigate", "roast"],
                        },
                        "once": {"type": "boolean"},
                    },
                    "required": ["target", "reaction"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "clear_watch_rules",
                "description": "Forget watch rule for target or 'all'.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "remember_note",
                "description": "Save a persistent memory note.",
                "parameters": {
                    "type": "object",
                    "properties": {"note": {"type": "string"}},
                    "required": ["note"],
                },
            },
        },
    ]

    if allow_walking:
        tools.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "body_pose",
                        "description": "Crouch (-2.5cm), bow (pitch_deg), lean (roll_deg), or stand tall (+1cm); auto-releases.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "z_cm": {"type": "number"},
                                "pitch_deg": {"type": "number"},
                                "roll_deg": {"type": "number"},
                                "hold_s": {"type": "number"},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "walk",
                        "description": "Walk or sprint in a direction.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                                "meters": {"type": "number"},
                                "fast": {"type": "boolean"},
                            },
                            "required": ["direction", "meters"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "turn",
                        "description": "Turn left or right in place.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "direction": {"type": "string", "enum": ["left", "right"]},
                                "degrees": {"type": "number"},
                            },
                            "required": ["direction", "degrees"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "find_and_act",
                        "description": "Visually hunt an object on the floor and kick, pick_up, or approach it.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "action": {"type": "string", "enum": ["kick", "pick_up", "approach"]},
                            },
                            "required": ["target", "action"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "do_skill",
                        "description": "Run RL trick IN PLACE: use for 'flamingo' (one leg) or 'ground_pick'. To kick an object, ALWAYS use find_and_act instead so you walk up to it first!",
                        "parameters": {
                            "type": "object",
                            "properties": {"skill": {"type": "string", "enum": ["kick_left", "kick_right", "ground_pick", "flamingo"]}},
                            "required": ["skill"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "choreograph_stunt",
                        "description": "Run multi-move routine.",
                        "parameters": {
                            "type": "object",
                            "properties": {"stunt": {"type": "string", "enum": ["dance", "tantrum", "peekaboo", "celebrate", "investigate"]}},
                            "required": ["stunt"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "follow_me",
                        "description": "Toggle continuous person-following.",
                        "parameters": {
                            "type": "object",
                            "properties": {"on": {"type": "boolean"}},
                            "required": ["on"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "stand_up",
                        "description": "Stand upright.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "sit_down",
                        "description": "Sit down on the floor.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "special_mode",
                        "description": "Toggle 50Hz onboard mode (theremin, laser_chase, soccer, wander).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string", "enum": ["laser_chase", "soccer", "theremin", "wander"]},
                                "on": {"type": "boolean"},
                            },
                            "required": ["mode", "on"],
                        },
                    },
                },
            ]
        )
    return tools


class MiniCpmOmniBrain:
    """Full-duplex 1 Hz living-pet brain powered by MiniCPM-o 5.5 (`llama-omni-server`)."""

    def __init__(
        self,
        duck: ChoCho,
        speaker: ChoChoSpeaker,
        tracker: VisionTracker,
        mood: MoodState,
        reflex: Optional[LivingReflexEngine],
        memory: Optional[SightingsMemory],
        executor: AutonomousBrain,
        server_url: str = DEFAULT_OMNI_URL,
        voice_mode: str = "native",  # "native" | "kokoro"
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ):
        self.duck = duck
        self.speaker = speaker
        self.tracker = tracker
        self.mood = mood
        self.reflex = reflex
        self.memory = memory
        self.executor = executor
        self.on_event = on_event

        self.server_url = server_url or DEFAULT_OMNI_URL
        self.voice_mode = voice_mode if voice_mode in ("native", "kokoro") else "native"
        self.preset = "autonomous_pet"
        self.custom_prompt = ""

        # Public telemetry surfaced in /api/status
        self.running = False
        self.connected = False
        self.status = "stopped"  # stopped | connecting | live | acting:<tool> | reconnecting | error
        self.last_reply = ""
        self.last_latency_ms = 0.0
        self.last_error = ""
        self.kv_cache_length = 0
        self.units_processed = 0
        self.busy = False

        # Audio input buffers (16 kHz float32)
        self._mic_lock = threading.Lock()
        self._mic_ring: collections.deque[np.ndarray] = collections.deque()
        self._mic_samples = 0
        self._injected_audio: collections.deque[np.ndarray] = collections.deque()
        self._speech_hang_until: float = 0.0  # Silero VAD gate hang-time so servo/footstep noise stays silent
        self._last_human_input_ts: float = 0.0  # Last real human speech or typed text (gates self-canceling stop_now)
        self._pre_speech_frames: collections.deque[np.ndarray] = collections.deque(maxlen=6)  # ~192ms pre-roll
        self.active_body_tool: str = ""

        # Optional frame supplier override (for offline tests without a real robot camera!)
        self.frame_provider: Optional[Callable[[], bytes]] = None
        self._fallback_jpeg = self._make_placeholder_jpeg()

        # Cross-thread queues to the asyncio WebSocket loop
        self._standalone_q: queue.Queue[str] = queue.Queue(maxsize=64)
        self._tool_result_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=64)
        self._audio_out_q: queue.Queue[Optional[tuple[np.ndarray, int]]] = queue.Queue(maxsize=32)

        # Lifecycle & worker controls
        self._stop_evt = threading.Event()
        self._reconnect_evt = threading.Event()
        self._ws_thread: Optional[threading.Thread] = None
        self._audio_thread: Optional[threading.Thread] = None
        self._body_lock = threading.Lock()
        self._body_thread: Optional[threading.Thread] = None

        # Edge-triggered sensor memory so standalone_events stay clean & non-spammy
        self._last_fallen = False
        self._last_obstacle_ts = 0.0
        self._last_yolo_sig = ""
        self._last_yolo_ts = 0.0
        self._last_rule_fire: dict[str, float] = {}

    @staticmethod
    def _make_placeholder_jpeg() -> bytes:
        img = Image.new("RGB", (640, 360), color=(20, 24, 34))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return buf.getvalue()

    def _emit(self, ev: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def check_health(self, timeout: float = 0.9) -> bool:
        _, health_url = normalize_omni_urls(self.server_url)
        try:
            r = httpx.get(health_url, timeout=timeout)
            return r.status_code == 200 and "ok" in r.text
        except Exception:
            return False

    def _system_prompt(self) -> str:
        base = self.custom_prompt.strip() or PRESETS.get(self.preset, PRESETS["autonomous_pet"])["prompt"]
        floor_line = (
            "Floor Mode is ON: you have full freedom to walk, turn, crouch/pose, dance, flamingo, follow your human, or hunt and kick/pick up objects!"
            if self.duck.allow_walking
            else "Floor Mode is OFF (on a desk): stay planted — DO NOT walk, turn, sit, pose, or chase; express yourself with head tilts, beak chomps, lights, quacks, and emotions!"
        )
        mem_summary = self.memory.prompt_summary() if self.memory else ""
        mood_ctx = self.mood.prompt_context() if self.mood else ""
        return (
            f"{base}\n\n"
            f"=== LIVING PET SOUL ===\n"
            f"You are ChoCho, a calm, curious, affectionate, slightly cheeky 25 cm robot duck living in this room.\n"
            f"You continuously see 1 FPS video from your eyes, hear live human speech from your head mic, and receive sensor events.\n"
            f"{floor_line}\n\n"
            f"HOW TO BEHAVE LIKE A REAL PET (IMPORTANT):\n"
            f"- LISTEN FIRST, STAY CALM: When nobody is speaking to you, stay SILENT (listen, no action) almost all the time! Do NOT narrate your own actions, do NOT repeat watch rules, and do NOT call tools over and over when nothing happened.\n"
            f"- RESPOND IMMEDIATELY TO YOUR HUMAN: The moment your human speaks to you, answer warmly in 2-to-7 punchy words and call at most ONE tool to do what they asked.\n"
            f"- IMPROVISE ONLY SPARINGLY: Occasionally when something genuinely new enters view or you feel playfully curious after long quiet, do ONE gentle expressive pet move (`move_head` curious tilt, `body_pose` crouch/lean, `move_beak` yawn/chomp, `set_light`, soft `quack`) — then chill quietly.\n"
            f"- NEVER INTERRUPT YOUR OWN ACTIONS: `find_and_act(target, action='kick'|'pick_up'|'approach')` ALREADY searches, walks up to the object, AND kicks/picks it up automatically! Wait for its tool result — NEVER call `do_skill` or `stop_now` while `find_and_act` is running!\n"
            f"- WATCH RULES: ONLY call `set_watch_rule` when the human explicitly teaches you a new rule ('if you see X, do Y') — NEVER re-save existing rules on your own.\n"
            f"- INSTANT BARGE-IN: Only call `stop_now` when the human explicitly tells you to stop, freeze, wait, or cancel.\n"
            f"- HONEST VISION: Only describe what you genuinely see in your live camera view.\n\n"
            f"[Current {mood_ctx}]"
            + (f"\n[{mem_summary}]" if mem_summary else "")
        )

    # ---- Lifecycle ----

    def start(self) -> None:
        if self.running:
            return
        self._stop_evt.clear()
        self._reconnect_evt.clear()
        self.running = True
        self.status = "connecting"
        self.last_error = ""
        self._audio_thread = threading.Thread(target=self._audio_playback_worker, daemon=True, name="omni-audio-out")
        self._audio_thread.start()
        self._ws_thread = threading.Thread(target=self._run_thread, daemon=True, name="omni-duplex-ws")
        self._ws_thread.start()
        self._emit({"type": "info", "message": f"🦆 MiniCPM-o 5.5 Full-Duplex starting ({self.server_url}, voice={self.voice_mode})..."})

    def stop(self) -> None:
        if not self.running:
            return
        self._stop_evt.set()
        self._reconnect_evt.set()
        self.abort_current()
        try:
            self._audio_out_q.put_nowait(None)
        except queue.Full:
            pass
        if self._ws_thread and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=4.0)
        if self._audio_thread and self._audio_thread.is_alive():
            self._audio_thread.join(timeout=2.0)
        self.running = False
        self.connected = False
        self.busy = False
        self.status = "stopped"
        self._emit({"type": "info", "message": "MiniCPM-o 5.5 Full-Duplex stopped."})

    def reconnect(self) -> None:
        """Apply updated preset, floor mode, voice mode, or server URL by reopening the live session (~700 ms)."""
        if self.running:
            self._reconnect_evt.set()

    def abort_current(self) -> None:
        self.executor.abort_current()

    # ---- Live Inputs (Mic PCM, Browser WAV, Studio Text, Reflex Events) ----

    def push_mic_audio(self, boosted_f32: np.ndarray, raw_rms: float, vad_prob: float, is_muted: bool) -> None:
        """Called every 32 ms (512 samples @ 16 kHz) by ChoChoMicListener while duplex mode is active.

        Uses Silero VAD as a zero-delay live noise gate (with 192ms pre-roll + 0.8s hang-time) so
        ChoCho's own servo whirs and laminate footsteps become clean digital silence instead of
        phantom speech, while real human voice flows straight through in real time!
        """
        if not self.running:
            return
        now = time.monotonic()
        raw_arr = np.asarray(boosted_f32, dtype=np.float32)

        if is_muted:
            # Hard echo suppression: ChoCho's speaker sits 3cm behind the head mic (rms 0.01..0.05),
            # so NEVER leak muted frames back into MiniCPM-o or it talks to its own echo!
            self._pre_speech_frames.clear()
            chunk = np.zeros(len(raw_arr), dtype=np.float32)
        else:
            # Live Silero speech gate: while walking/moving require slightly higher energy to block footstep thumps
            min_rms = 0.0009 if self.busy else 0.00032
            speech_detected = (vad_prob >= 0.26 and raw_rms >= min_rms) or (vad_prob >= 0.50 and raw_rms >= 0.00022)
            if speech_detected:
                was_silent = now >= self._speech_hang_until
                self._speech_hang_until = now + 0.90
                self._last_human_input_ts = now
                if was_silent:
                    logger.info("Human speech -> MiniCPM-o (rms=%.4f vad=%.2f)", raw_rms, vad_prob)
                    if self._pre_speech_frames:
                        # Prepend ~192ms of pre-roll so the first syllable is crisp and unclipped
                        with self._mic_lock:
                            for pre in self._pre_speech_frames:
                                self._mic_ring.append(pre)
                                self._mic_samples += len(pre)
                        self._pre_speech_frames.clear()
                chunk = raw_arr
            elif now < self._speech_hang_until:
                chunk = raw_arr
            else:
                self._pre_speech_frames.append(raw_arr)
                chunk = np.zeros(len(raw_arr), dtype=np.float32)

        with self._mic_lock:
            self._mic_ring.append(chunk)
            self._mic_samples += len(chunk)
            # Keep at most 2.5 seconds buffered so we always stream fresh live audio
            while self._mic_samples > SAMPLE_RATE_IN * 2.5 and self._mic_ring:
                dropped = self._mic_ring.popleft()
                self._mic_samples -= len(dropped)

    def push_wav_bytes(self, wav_bytes: bytes) -> None:
        """Feed a 16 kHz PCM_16 WAV clip (e.g. from Browser/Phone mic) straight into the live duplex audio stream."""
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
            if sr != SAMPLE_RATE_IN and pcm.size > 0:
                new_len = int(round(len(pcm) * SAMPLE_RATE_IN / sr))
                pcm = np.interp(
                    np.linspace(0, len(pcm) - 1, new_len),
                    np.arange(len(pcm)),
                    pcm,
                ).astype(np.float32)
            # Pad to whole 1.0s units + 1.0s trailing silence so the model hears the full sentence cleanly
            rem = len(pcm) % UNIT_SAMPLES
            if rem:
                pcm = np.concatenate([pcm, np.zeros(UNIT_SAMPLES - rem, dtype=np.float32)])
            pcm = np.concatenate([pcm, np.zeros(UNIT_SAMPLES, dtype=np.float32)])
            with self._mic_lock:
                for i in range(0, len(pcm), UNIT_SAMPLES):
                    self._injected_audio.append(pcm[i : i + UNIT_SAMPLES].copy())
            self._last_human_input_ts = time.monotonic() + len(pcm) / float(SAMPLE_RATE_IN)
            self._emit({"type": "info", "message": f"🎤 Queued {len(pcm)/SAMPLE_RATE_IN:.0f}s voice clip -> MiniCPM-o 5.5"})
        except Exception as e:
            logger.warning("push_wav_bytes failed: %s", e)

    def inject_event(self, text: str, source: str = "sensor") -> dict[str, Any]:
        """Push a text message or sensor alert into MiniCPM-o 5.5's live `<input_event_slot>`."""
        clean = text.strip()
        if not clean:
            return {"ok": False, "error": "empty event"}
        if not self.running:
            return {"ok": False, "error": "MiniCPM-o 5.5 brain is not running"}
        prefix = "[Human typed to you]: " if source == "studio_text" else f"[{source}]: "
        try:
            self._standalone_q.put_nowait(prefix + clean)
        except queue.Full:
            try:
                self._standalone_q.get_nowait()
                self._standalone_q.put_nowait(prefix + clean)
            except Exception:
                pass
        if source == "studio_text":
            self._last_human_input_ts = time.monotonic()
            self._emit({"type": "stt", "text": clean, "stt_ms": 0, "engine": "MiniCPM-o 5.5"})
        return {"ok": True, "queued": True, "engine": "minicpm_omni"}

    @staticmethod
    def _normalize_speech_chunk(arr: np.ndarray) -> np.ndarray:
        """Bring quiet 24-bit facemic speech up to broadcast loudness (~0.75 peak) while keeping digital silence at 0."""
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak < 0.008:
            return arr
        # Boost quiet human speech cleanly (up to 10x on top of 49x preamp) so MiniCPM-o hears every word crisply!
        gain = min(0.75 / peak, 10.0)
        if gain > 1.05:
            return np.clip(arr * gain, -0.95, 0.95).astype(np.float32)
        return arr

    def _pop_1s_audio_b64(self) -> str:
        with self._mic_lock:
            if self._injected_audio:
                chunk = self._injected_audio.popleft()
                return base64.b64encode(chunk.astype("<f4").tobytes()).decode("ascii")
            if self._mic_samples >= UNIT_SAMPLES:
                parts: list[np.ndarray] = []
                need = UNIT_SAMPLES
                while need > 0 and self._mic_ring:
                    head = self._mic_ring.popleft()
                    self._mic_samples -= len(head)
                    if len(head) <= need:
                        parts.append(head)
                        need -= len(head)
                    else:
                        parts.append(head[:need])
                        rem = head[need:]
                        self._mic_ring.appendleft(rem)
                        self._mic_samples += len(rem)
                        need = 0
                arr = np.concatenate(parts) if parts else np.zeros(UNIT_SAMPLES, dtype=np.float32)
                if len(arr) < UNIT_SAMPLES:
                    arr = np.pad(arr, (0, UNIT_SAMPLES - len(arr)))
                arr = self._normalize_speech_chunk(arr)
                return base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")
            if self._mic_samples > 0:
                parts = list(self._mic_ring)
                self._mic_ring.clear()
                self._mic_samples = 0
                arr = np.concatenate(parts)
                if len(arr) < UNIT_SAMPLES:
                    arr = np.pad(arr, (0, UNIT_SAMPLES - len(arr)))
                else:
                    arr = arr[:UNIT_SAMPLES]
                arr = self._normalize_speech_chunk(arr)
                return base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")
        return base64.b64encode(np.zeros(UNIT_SAMPLES, dtype="<f4").tobytes()).decode("ascii")

    def _grab_live_jpeg_b64(self) -> str:
        if self.frame_provider is not None:
            try:
                jpg = self.frame_provider()
                if jpg:
                    return base64.b64encode(jpg).decode("ascii")
            except Exception:
                pass
        try:
            jpg = self.duck.grab_frame_jpeg(max_dim=640, quality=80)
            if jpg:
                self._fallback_jpeg = jpg
                return base64.b64encode(jpg).decode("ascii")
        except Exception:
            pass
        return base64.b64encode(self._fallback_jpeg).decode("ascii")

    def _poll_sensor_events(self) -> None:
        """Edge-trigger critical non-visual hardware alerts into `<input_event_slot>`.

        MiniCPM-o 5.5 already sees 1 FPS live camera video directly, so we do NOT poke it with
        periodic YOLO label summaries (which caused self-chatter and mic muting).
        """
        now = time.monotonic()
        # 1) Fallen state transitions
        if self.duck.fallen != self._last_fallen:
            self._last_fallen = self.duck.fallen
            if self.duck.fallen:
                self.inject_event("ALERT: You just fell onto your side on the floor! Ask your human to stand you back up.", source="body_sensor")
            else:
                self.inject_event("You are upright on your feet again!", source="body_sensor")

        # 2) Imminent ToF obstacle alert (only when very close < 18cm and throttled every 10s)
        c = self.duck.tof.center_cm
        if c is not None and c < 18 and not self.busy and (now - self._last_obstacle_ts) > 10.0:
            self._last_obstacle_ts = now
            self.inject_event(f"ToF sensor: close obstacle only {c}cm right in front of your beak!", source="tof")

    # ---- Audio Playback Thread ----

    def _audio_playback_worker(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._audio_out_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break
            samples, sr = item
            try:
                self.speaker.play_pcm_f32(samples, sr=sr)
            except Exception as e:
                logger.warning("Omni native audio playback error: %s", e)

    # ---- Non-blocking Tool Dispatcher (with Instant Barge-In!) ----

    def _dispatch_tool_call(self, call_id: str, fn: str, args: dict[str, Any]) -> None:
        logger.info("MiniCPM-o TOOL CALL [%s]: %s(%s)", call_id, fn, args)
        self._emit({"type": "tool_start", "name": fn, "args": args, "step": 1, "engine": "minicpm_omni"})

        if fn == "stop_now":
            # Prevent MiniCPM-o from self-canceling an active action when nobody actually spoke!
            recent_human = (time.monotonic() - self._last_human_input_ts) < 5.0
            if self._body_lock.locked() and not recent_human:
                logger.info("Ignoring autonomous stop_now during active %s (no recent human speech)", self.active_body_tool)
                res = {
                    "ok": False,
                    "busy": True,
                    "running": self.active_body_tool,
                    "note": f"{self.active_body_tool} is in progress — let it finish cleanly!",
                }
                self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
                self._tool_result_q.put((call_id, res))
                return
            self.executor.abort_current()
            try:
                self.duck.stop()
            except Exception:
                pass
            res = {"ok": True, "stopped": True}
            self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
            self._tool_result_q.put((call_id, res))
            return

        if fn in INSTANT_TOOLS:
            # Don't let stray move_head calls jerk the camera away while YOLO is hunting or kicking!
            if fn == "move_head" and self._body_lock.locked():
                res = {
                    "ok": False,
                    "busy": True,
                    "running": self.active_body_tool,
                    "note": "Head is tracking the active body action; wait until it finishes.",
                }
                self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
                self._tool_result_q.put((call_id, res))
                return

            def _run_instant():
                self.executor._abort_evt.clear()
                res, _ = self.executor._execute_action(fn, args)
                self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
                self._tool_result_q.put((call_id, res))

            threading.Thread(target=_run_instant, daemon=True).start()
            return

        # Body-moving tool: NEVER silently abort an in-progress hunt/walk/skill!
        # Only explicit `stop_now` preempts — otherwise report busy so the current move finishes cleanly.
        if self._body_lock.locked():
            logger.info("Ignoring %s while body is busy running %s", fn, self.active_body_tool)
            res = {
                "ok": False,
                "busy": True,
                "running": self.active_body_tool,
                "note": (
                    f"Already executing {self.active_body_tool} (it walks right up and finishes automatically). "
                    "Do NOT call stop_now or another kick — just watch and cheer until it completes!"
                ),
            }
            self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
            self._tool_result_q.put((call_id, res))
            return

        def _run_body():
            with self._body_lock:
                self.executor._abort_evt.clear()
                self.duck._move_stop.clear()
                self.busy = True
                self.active_body_tool = fn
                self.status = f"acting:{fn}"
                try:
                    self.executor.suppress_action_tts = True
                    res, _ = self.executor._execute_action(fn, args)
                    self.executor._record_outcome(fn, args, res)
                except Exception as e:
                    res = {"ok": False, "error": str(e)}
                finally:
                    self.executor.suppress_action_tts = False
                    self.busy = False
                    self.active_body_tool = ""
                    if self.connected:
                        self.status = "live"
                    if self.reflex:
                        self.reflex.note_human_activity()
                self._emit({"type": "tool_done", "name": fn, "args": args, "result": res})
                self._tool_result_q.put((call_id, res))

        self._body_thread = threading.Thread(target=_run_body, daemon=True)
        self._body_thread.start()

    # ---- Async WebSocket Full-Duplex Session Loop ----

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_supervise())
        finally:
            loop.close()

    async def _ws_supervise(self) -> None:
        while not self._stop_evt.is_set():
            self._reconnect_evt.clear()
            ws_url, _ = normalize_omni_urls(self.server_url)
            try:
                await self._run_session(ws_url)
            except Exception as e:
                self.connected = False
                self.last_error = str(e)
                if not self._stop_evt.is_set():
                    self.status = "reconnecting"
                    logger.warning("MiniCPM-o session error (%s) — retrying in 2.5s...", e)
                    self._emit({"type": "error", "message": f"MiniCPM-o disconnected: {e} (retrying...)"})
                    await asyncio.sleep(2.5)

    async def _run_session(self, ws_url: str) -> None:
        self.status = "connecting"
        use_native_tts = self.voice_mode == "native"
        init_payload = {
            "mode": "full_duplex",
            "fc_duplex": True,
            "input_mode": "omni",
            "generate_audio": use_native_tts,
            "system": {
                "segments": [{"kind": "text", "text": self._system_prompt()}],
                "tools": build_omni_tools(allow_walking=self.duck.allow_walking),
            },
            "config": {
                "decode_mode": "sampling",
                "decoding_policy": "constrained_decoding",
            },
        }

        async with websockets.connect(
            ws_url,
            max_size=32 * 1024 * 1024,
            open_timeout=20,
            ping_interval=None,
        ) as ws:
            t_init = time.monotonic()
            await ws.send(json.dumps({"type": "session.init", "payload": init_payload}))
            raw_first = await asyncio.wait_for(ws.recv(), timeout=45.0)
            first = json.loads(raw_first)
            if first.get("type") != "session.created":
                raise RuntimeError(f"session.init failed: {first}")

            init_ms = (time.monotonic() - t_init) * 1000.0
            self.connected = True
            self.last_error = ""
            self.status = "live"
            self.kv_cache_length = int((first.get("metrics") or {}).get("kv_cache_length") or 0)
            logger.info("MiniCPM-o 5.5 full-duplex LIVE in %.0fms (kv=%d, voice=%s)", init_ms, self.kv_cache_length, self.voice_mode)
            self._emit({
                "type": "info",
                "message": f"🟢 MiniCPM-o 5.5 LIVE in {init_ms:.0f}ms! Watching & listening at 1 Hz (voice={self.voice_mode}).",
            })

            unit_send_ts: dict[int, float] = {}
            committed_ev = asyncio.Event()
            closed_ev = asyncio.Event()
            committed_n = 0
            current_unit = -1

            # Per-utterance speech accumulators
            spoken_text_buf: list[str] = []
            spoken_audio_buf: list[np.ndarray] = []
            spoken_sr = 24000
            unit_had_speech = False
            quiet_units_after_speech = 0

            def flush_utterance() -> None:
                nonlocal spoken_text_buf, spoken_audio_buf
                text = " ".join(s.strip() for s in spoken_text_buf if s.strip()).strip()
                if text:
                    self.last_reply = text
                    logger.info("MiniCPM-o SPOKE (%.0fms): %r", self.last_latency_ms, text)
                    self._emit({"type": "speak", "text": text, "latency_ms": round(self.last_latency_ms, 1), "engine": "minicpm_omni"})
                    if not use_native_tts:
                        self.speaker.speak_async(text)
                if use_native_tts and spoken_audio_buf:
                    merged = np.concatenate(spoken_audio_buf)
                    try:
                        self._audio_out_q.put_nowait((merged, spoken_sr))
                    except queue.Full:
                        pass
                spoken_text_buf = []
                spoken_audio_buf = []

            async def reader() -> None:
                nonlocal committed_n, current_unit, spoken_sr, unit_had_speech, quiet_units_after_speech
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                    except Exception:
                        closed_ev.set()
                        committed_ev.set()
                        return
                    ev = json.loads(raw)
                    et = ev.get("type", "")

                    if et == "response.unit.started":
                        current_unit = int(ev.get("unit_index", current_unit + 1))
                        unit_had_speech = False
                    elif et == "response.spoken.delta":
                        for st in ev.get("steps") or []:
                            if st.get("kind") == "text" and st.get("text"):
                                spoken_text_buf.append(str(st["text"]))
                                unit_had_speech = True
                        if ev.get("audio"):
                            b = base64.b64decode(ev["audio"])
                            if b:
                                spoken_sr = int(ev.get("sample_rate") or 24000)
                                arr = np.frombuffer(b[: (len(b) // 4) * 4], dtype="<f4").copy()
                                if arr.size:
                                    spoken_audio_buf.append(arr)
                                    unit_had_speech = True
                    elif et == "response.spoken.delta.audio":
                        if ev.get("audio"):
                            b = base64.b64decode(ev["audio"])
                            if b:
                                spoken_sr = int(ev.get("sample_rate") or 24000)
                                arr = np.frombuffer(b[: (len(b) // 4) * 4], dtype="<f4").copy()
                                if arr.size:
                                    spoken_audio_buf.append(arr)
                                    unit_had_speech = True
                    elif et == "response.tool_call.done":
                        call = dict(ev.get("call") or {})
                        cid = str(call.get("id") or call.get("tool_call_id") or ev.get("tool_call_id") or "")
                        fn = str(call.get("name") or "")
                        raw_args = call.get("arguments") or {}
                        if isinstance(raw_args, str):
                            try:
                                raw_args = json.loads(raw_args)
                            except Exception:
                                raw_args = {}
                        if fn and cid:
                            self._dispatch_tool_call(cid, fn, raw_args if isinstance(raw_args, dict) else {})
                    elif et == "response.spoken.end":
                        reason = str(ev.get("reason") or "").lower()
                        if reason in ("turn_eos", "eos", "end", "stop") or ev.get("turn_ended"):
                            if spoken_text_buf or spoken_audio_buf:
                                flush_utterance()
                                quiet_units_after_speech = 0
                    elif et == "response.unit.metrics":
                        kv = ev.get("kv_cache_length")
                        if isinstance(kv, int):
                            self.kv_cache_length = kv
                    elif et == "response.unit.committed":
                        uidx = int(ev.get("unit_index", current_unit))
                        if uidx in unit_send_ts:
                            self.last_latency_ms = (time.monotonic() - unit_send_ts[uidx]) * 1000.0
                        self.units_processed += 1
                        if unit_had_speech:
                            quiet_units_after_speech = 0
                            # Also flush immediately if >= 2.0s of native audio is buffered so long utterances play smoothly
                            total_s = sum(len(a) for a in spoken_audio_buf) / float(spoken_sr)
                            if use_native_tts and total_s >= 2.0:
                                flush_utterance()
                        else:
                            if spoken_text_buf or spoken_audio_buf:
                                quiet_units_after_speech += 1
                                if quiet_units_after_speech >= 1:
                                    flush_utterance()
                                    quiet_units_after_speech = 0
                        committed_n += 1
                        committed_ev.set()
                    elif et in ("session.closed", "error"):
                        logger.info("MiniCPM-o server %s: %s", et, ev)
                        closed_ev.set()
                        committed_ev.set()
                        return

            rtask = asyncio.create_task(reader())
            unit_idx = 0
            ev_counter = 0

            try:
                while not self._stop_evt.is_set() and not self._reconnect_evt.is_set() and not closed_ev.is_set():
                    t_unit = time.monotonic()

                    # Rotate cleanly before context fills up (only when idle so we never cut off speech/action)
                    if self.kv_cache_length >= KV_ROTATE_THRESHOLD and not self.busy and not spoken_text_buf and not spoken_audio_buf:
                        logger.info("KV cache reached %d — rotating MiniCPM-o session cleanly (~700ms)...", self.kv_cache_length)
                        break

                    # Poll live sensors for edge-triggered standalone events
                    self._poll_sensor_events()

                    # Drain pending tool results first
                    while True:
                        try:
                            cid, res = self._tool_result_q.get_nowait()
                        except queue.Empty:
                            break
                        await ws.send(json.dumps({
                            "type": "input.tool_result",
                            "tool_call_id": cid,
                            "content": res,
                        }))

                    # Drain pending standalone events
                    while True:
                        try:
                            sev = self._standalone_q.get_nowait()
                        except queue.Empty:
                            break
                        ev_counter += 1
                        await ws.send(json.dumps({
                            "type": "input.standalone_event",
                            "event_id": f"ev_{ev_counter:06d}",
                            "content": sev,
                        }))

                    # Stream 1.0 s audio + live 640x360 camera JPEG
                    aud_b64 = self._pop_1s_audio_b64()
                    jpg_b64 = self._grab_live_jpeg_b64()

                    committed_ev.clear()
                    unit_send_ts[unit_idx] = time.monotonic()
                    await ws.send(json.dumps({
                        "type": "input.append",
                        "input": {
                            "input_id": f"u_{unit_idx:06d}",
                            "audio": aud_b64,
                            "video_frames": [jpg_b64],
                        },
                    }))

                    target_commit = unit_idx + 1
                    while committed_n < target_commit and not closed_ev.is_set() and not self._stop_evt.is_set():
                        committed_ev.clear()
                        try:
                            await asyncio.wait_for(committed_ev.wait(), timeout=20.0)
                        except asyncio.TimeoutError:
                            raise RuntimeError(f"timed out waiting for unit {unit_idx} commit")
                    unit_idx += 1

                    # Keep smooth 1.0 Hz real-time cadence (never flood faster than 1 unit/sec!)
                    elapsed = time.monotonic() - t_unit
                    if elapsed < 0.96 and not self._stop_evt.is_set() and not self._reconnect_evt.is_set():
                        await asyncio.sleep(0.96 - elapsed)

                flush_utterance()
                if not closed_ev.is_set():
                    await ws.send(json.dumps({"type": "session.close"}))
                    try:
                        await asyncio.wait_for(closed_ev.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        pass
            finally:
                self.connected = False
                rtask.cancel()
                try:
                    await rtask
                except asyncio.CancelledError:
                    pass
