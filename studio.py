"""ChoCho Living Robot v2 Studio — Gemma 4 E4B (Native Audio + Vision) + 58 FPS YOLOWorld + Silero VAD.

Run with:
  .venv/bin/python studio.py
Open in browser:
  http://127.0.0.1:8765
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import cv2
import httpx
import numpy as np
import uvicorn
from dotenv import dotenv_values
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from brain_agent import PRESETS, AutonomousBrain
from chocho import COLORS, EMOTIONS, SKILLS, SOUNDS, ChoCho
from chocho_audio import VOICE_OPTIONS, ChoChoMicListener, ChoChoSpeaker
from geometry3d import SightingsMemory
from living_reflex import LivingReflexEngine, MoodState
from omni_brain import DEFAULT_OMNI_URL, MiniCpmOmniBrain
from vision_tracker import VisionTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)-12s %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logger = logging.getLogger("studio")

_ui_clients: set[WebSocket] = set()
_ui_loop: Optional[asyncio.AbstractEventLoop] = None
_event_log: list[dict[str, Any]] = []


def broadcast_event(ev: dict[str, Any]) -> None:
    ev = {**ev, "ts": time.time()}
    _event_log.append(ev)
    if len(_event_log) > 100:
        del _event_log[:-100]
    if _ui_loop and _ui_clients:
        payload = json.dumps(ev)
        for ws in list(_ui_clients):
            asyncio.run_coroutine_threadsafe(_safe_send(ws, payload), _ui_loop)


async def _safe_send(ws: WebSocket, payload: str) -> None:
    try:
        await ws.send_text(payload)
    except Exception:
        _ui_clients.discard(ws)


# ---- Core Embodied Stack ----

duck = ChoCho()
tracker = VisionTracker()
mood = MoodState()
memory = SightingsMemory()
mic: Optional[ChoChoMicListener] = None


def mute_mic(seconds: float) -> None:
    if mic is not None:
        mic.mute_for(seconds)


duck.on_mute_mic = mute_mic

speaker = ChoChoSpeaker(
    on_lip_sync=duck.lip_sync_step,
    on_speech_done=duck.lip_sync_end,
    on_mute_mic=mute_mic,
)

brain: Optional[AutonomousBrain] = None
omni_brain: Optional[MiniCpmOmniBrain] = None

_env_vals = dotenv_values(Path(__file__).resolve().parent / ".env")
active_brain: str = (os.environ.get("CHOCHO_BRAIN") or _env_vals.get("CHOCHO_BRAIN") or "gemma4").strip().lower()
if active_brain not in ("gemma4", "minicpm_omni"):
    active_brain = "gemma4"
_default_omni_url = (os.environ.get("MINICPM_OMNI_URL") or _env_vals.get("MINICPM_OMNI_URL") or DEFAULT_OMNI_URL).strip()
_default_omni_voice = (os.environ.get("MINICPM_VOICE_MODE") or _env_vals.get("MINICPM_VOICE_MODE") or "native").strip().lower()


def _is_brain_busy() -> bool:
    if active_brain == "minicpm_omni" and omni_brain is not None:
        return bool(omni_brain.busy)
    return bool(brain and brain.busy)


def _trigger_brain(text: str, source: str) -> None:
    if active_brain == "minicpm_omni" and omni_brain is not None:
        omni_brain.inject_event(text, source=source)
    elif brain is not None:
        brain.handle_user_input(text, source=source)


reflex = LivingReflexEngine(
    duck=duck,
    speaker=speaker,
    tracker=tracker,
    mood=mood,
    is_brain_busy=_is_brain_busy,
    memory=memory,
    on_trigger_brain=_trigger_brain,
    on_event=broadcast_event,
)

brain = AutonomousBrain(
    duck=duck,
    speaker=speaker,
    tracker=tracker,
    mood=mood,
    reflex=reflex,
    memory=memory,
    on_event=broadcast_event,
)

omni_brain = MiniCpmOmniBrain(
    duck=duck,
    speaker=speaker,
    tracker=tracker,
    mood=mood,
    reflex=reflex,
    memory=memory,
    executor=brain,
    server_url=_default_omni_url,
    voice_mode=_default_omni_voice,
    on_event=broadcast_event,
)


def switch_brain(
    backend: str,
    server_url: Optional[str] = None,
    voice_mode: Optional[str] = None,
) -> dict[str, Any]:
    """Live-switch between local Gemma 4 E4B and remote MiniCPM-o 5.5 Full-Duplex."""
    global active_brain
    target = backend.strip().lower()
    if target not in ("gemma4", "minicpm_omni"):
        return {"ok": False, "error": f"Unknown brain backend: {backend}"}

    assert brain is not None and omni_brain is not None and mic is not None
    need_reconnect = False
    if server_url is not None and server_url.strip() and server_url.strip() != omni_brain.server_url:
        omni_brain.server_url = server_url.strip()
        need_reconnect = True
    if voice_mode is not None and voice_mode.strip().lower() in ("native", "kokoro"):
        vm = voice_mode.strip().lower()
        if vm != omni_brain.voice_mode:
            omni_brain.voice_mode = vm
            need_reconnect = True

    omni_brain.preset = brain.preset
    omni_brain.custom_prompt = brain.custom_prompt

    if target == "minicpm_omni":
        active_brain = "minicpm_omni"
        brain.abort_current()
        mic.duplex_passthrough = True
        # MiniCPM-o 5.5 already watches 1 FPS continuously; disable redundant Gemma Auto-Think ticks
        reflex.auto_think_enabled = False
        # Keep ONE single voice: suppress Kokoro reflex speech whenever MiniCPM-o native voice is active
        reflex.suppress_tts = omni_brain.voice_mode == "native"
        if not omni_brain.running:
            omni_brain.start()
        elif need_reconnect:
            omni_brain.reconnect()
        broadcast_event({"type": "info", "message": f"⚡ Active brain switched → MiniCPM-o 5.5 Full-Duplex ({omni_brain.server_url}, voice={omni_brain.voice_mode})"})
    else:
        active_brain = "gemma4"
        omni_brain.stop()
        mic.duplex_passthrough = False
        reflex.suppress_tts = False
        broadcast_event({"type": "info", "message": "🧠 Active brain switched → Gemma 4 E4B (Local Audio+Vision)"})

    return {
        "ok": True,
        "active_brain": active_brain,
        "omni_url": omni_brain.server_url,
        "omni_voice_mode": omni_brain.voice_mode,
        "omni_running": omni_brain.running,
    }


def on_speech_wav(wav_bytes: bytes, dur_s: float, peak: float) -> None:
    if active_brain != "gemma4":
        return
    logger.info("Silero VAD captured %.2fs voice clip (peak=%.5f) -> Gemma 4 E4B", dur_s, peak)
    threading.Thread(
        target=brain.handle_audio_wav,
        args=(wav_bytes, dur_s, peak),
        daemon=True,
    ).start()


def on_mic_state(state: str) -> None:
    broadcast_event({"type": "mic_state", "state": state})
    if state == "hearing":
        # <100ms Wall-E attention perk the exact instant human speech starts!
        threading.Thread(target=reflex.on_hearing_start, daemon=True).start()


mic = ChoChoMicListener(
    on_speech_wav=on_speech_wav,
    on_state=on_mic_state,
    on_raw_audio=omni_brain.push_mic_audio,
)


def _make_offline_frame() -> bytes:
    img = np.full((360, 640, 3), (14, 17, 25), dtype=np.uint8)
    cv2.putText(img, "Waiting for ChoCho camera tunnel...", (115, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (160, 175, 205), 2, cv2.LINE_AA)
    cv2.putText(img, "Turn ChoCho on + hold face pinhole 5s -> run start.sh", (82, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (105, 120, 150), 1, cv2.LINE_AA)
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes()


OFFLINE_JPEG = _make_offline_frame()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ui_loop
    _ui_loop = asyncio.get_running_loop()

    def _warmup():
        speaker.warmup()
        mic.load_vad()
        tracker.load()
        reflex.start()
        if active_brain == "minicpm_omni":
            switch_brain("minicpm_omni")

    threading.Thread(target=_warmup, daemon=True).start()
    yield
    if omni_brain is not None:
        omni_brain.stop()
    reflex.stop()
    mic.stop()
    duck.native.stop()
    duck.tof.stop()


app = FastAPI(title="ChoCho Living Robot v2", lifespan=lifespan)


# ---- Status & Camera Stream ----

@app.get("/api/status")
def api_status() -> dict[str, Any]:
    robot_ok = False
    battery = None
    mode = "offline"
    try:
        h = duck.health()
        robot_ok = bool(h.get("healthy", True))
        battery = round(h.get("battery", {}).get("percent", 0.0), 1)
        mode = duck.mode().get("mode")
    except Exception:
        mode = "offline"

    gemma_ok = False
    try:
        r = httpx.get("http://127.0.0.1:18080/health", timeout=0.6)
        gemma_ok = r.status_code == 200
    except Exception:
        pass

    omni_ok = omni_brain.connected or omni_brain.check_health(timeout=0.6)
    is_omni = active_brain == "minicpm_omni"

    return {
        "robot_ok": robot_ok,
        "transport": duck.transport,
        "native_configured": duck.native.configured,
        "native_connected": duck.native.connected,
        "native_host": duck.native.host,
        "native_robot_id": duck.native.robot_id,
        "native_error": duck.native.last_error,
        "battery": battery,
        "robot_mode": mode,
        "posture": duck.policy,
        "last_action": duck.last_action,
        "allow_walking": duck.allow_walking,
        "tof": duck.tof.summary(),
        "beak_grip": duck.beak_grip.to_dict(),
        "active_brain": active_brain,
        "gemma_ok": gemma_ok,
        "omni_ok": omni_ok,
        "omni_url": omni_brain.server_url,
        "omni_voice_mode": omni_brain.voice_mode,
        "omni_running": omni_brain.running,
        "omni_connected": omni_brain.connected,
        "omni_status": omni_brain.status,
        "omni_kv": omni_brain.kv_cache_length,
        "omni_units": omni_brain.units_processed,
        "omni_error": omni_brain.last_error,
        "llm_ok": omni_ok if is_omni else gemma_ok,
        "llm_name": "MiniCPM-o 5.5 Full-Duplex" if is_omni else "Gemma 4 E4B (Audio+Vision)",
        "mic_running": mic.running,
        "mic_state": mic.vad_state,
        "mic_rms": round(mic.live_rms, 5),
        "vad_prob": round(mic.live_vad_prob, 3),
        "mic_sensitivity": mic.sensitivity,
        "wake_word_only": brain.wake_word_only,
        "last_heard": brain.last_heard,
        "brain_status": omni_brain.status if is_omni else brain.status,
        "brain_busy": omni_brain.busy if is_omni else brain.busy,
        "preset": brain.preset,
        "last_reply": omni_brain.last_reply if is_omni else brain.last_reply,
        "latency_ms": round(omni_brain.last_latency_ms if is_omni else brain.last_latency_ms, 1),
        "output_target": speaker.output_target,
        "voice": speaker.voice,
        "voices": VOICE_OPTIONS,
        "mood": mood.to_dict(),
        "memory_summary": memory.prompt_summary(),
        "watch_rules": memory.list_rules(),
        "history_turns": len(brain.history) // 2,
        "reflex_behavior": reflex.active_behavior,
        "reflexes_enabled": reflex.reflexes_enabled,
        "eye_contact_enabled": reflex.eye_contact_enabled,
        "auto_think_enabled": reflex.auto_think_enabled,
        "free_will_roam": reflex.free_will_roam,
        "follow_mode": reflex.follow_mode,
        "hud_enabled": tracker.hud_enabled,
        "show_tof_dots": tracker.show_tof_dots,
        "yolo_fps": tracker.latest_fps,
        "yolo_sees": tracker.summary_text(),
        "presets": {k: {"name": v["name"], "emoji": v["emoji"]} for k, v in PRESETS.items()},
        "emotions": EMOTIONS,
        "skills": SKILLS,
        "sounds": SOUNDS,
        "colors": COLORS,
    }


@app.get("/api/camera.mjpeg")
def api_camera_mjpeg():
    def gen():
        while True:
            jpg = reflex.get_annotated_jpeg(quality=80)
            if jpg is None:
                try:
                    jpg = duck.grab_frame_jpeg(max_dim=640, quality=78)
                except Exception:
                    jpg = OFFLINE_JPEG
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            )
            time.sleep(0.11)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---- Voice & Living Brain Controls ----

class VoiceStartReq(BaseModel):
    preset: str = "autonomous_pet"
    custom_prompt: str = ""
    output_target: str = "duck"
    voice: str = "am_puck"
    sensitivity: float = 1.0
    wake_word_only: bool = False


@app.post("/api/voice/start")
def api_voice_start(req: VoiceStartReq) -> dict[str, Any]:
    brain.preset = req.preset
    brain.custom_prompt = req.custom_prompt
    brain.wake_word_only = req.wake_word_only
    reflex.phone_police_active = req.preset == "phone_police"
    speaker.output_target = req.output_target
    speaker.voice = req.voice
    mic.sensitivity = max(0.3, min(3.0, float(req.sensitivity)))
    mic.start()
    return {"ok": True, "mic_running": mic.running}


@app.post("/api/voice/stop")
def api_voice_stop() -> dict[str, Any]:
    mic.stop()
    return {"ok": True, "mic_running": False}


class BrainSwitchReq(BaseModel):
    backend: str
    server_url: Optional[str] = None
    voice_mode: Optional[str] = None


@app.post("/api/brain/switch")
def api_brain_switch(req: BrainSwitchReq) -> dict[str, Any]:
    return switch_brain(req.backend, server_url=req.server_url, voice_mode=req.voice_mode)


@app.post("/api/voice/upload")
async def api_voice_upload(request: Request) -> dict[str, Any]:
    """Receive 16 kHz WAV recorded in Browser/iPhone Mic -> route to active brain (MiniCPM-o 5.5 or Gemma 4 E4B)."""
    wav_bytes = await request.body()
    if len(wav_bytes) < 512:
        return {"ok": False, "error": "Audio clip too short"}
    dur_s = max(0.3, (len(wav_bytes) - 44) / 32000.0)
    if active_brain == "minicpm_omni":
        logger.info("Browser/Phone Mic uploaded %.2fs WAV (%d bytes) -> MiniCPM-o 5.5", dur_s, len(wav_bytes))
        omni_brain.push_wav_bytes(wav_bytes)
        return {"ok": True, "bytes": len(wav_bytes), "engine": "minicpm_omni"}
    logger.info("Browser/Phone Mic uploaded %.2fs WAV (%d bytes) -> Gemma 4 E4B", dur_s, len(wav_bytes))
    threading.Thread(
        target=brain.handle_audio_wav,
        args=(wav_bytes, dur_s, 0.5),
        daemon=True,
    ).start()
    return {"ok": True, "bytes": len(wav_bytes), "engine": "gemma4"}


class NativeConfigReq(BaseModel):
    host: str = ""
    setup_code: str = ""


@app.post("/api/native/config")
def api_native_config(req: NativeConfigReq) -> dict[str, Any]:
    """Save factory card setup code (`md1:<id>:<64-hex>`) to .env & connect over Zero-Pin-Press port 9443!"""
    res = duck.native.configure(req.host, req.setup_code, persist=True)
    if res.get("ok"):
        broadcast_event({
            "type": "info",
            "message": f"Native Port-9443 configured for {res.get('robot_id', req.host)} — connecting without pin press!",
        })
    return res


class LookAtReq(BaseModel):
    x: float
    y: float


@app.post("/api/duck/look_at")
def api_look_at(req: LookAtReq) -> dict[str, Any]:
    """Click-to-Look directly on ChoCho's camera feed (normalized 0..1, 0..1)."""
    try:
        res = duck.aim_at_pixel(req.x, req.y)
        broadcast_event({"type": "info", "message": f"👁️ Clicked to look at ({req.x:.2f}, {req.y:.2f})"})
        return res
    except Exception as e:
        return {"ok": False, "error": str(e)}


class CommandReq(BaseModel):
    text: str
    preset: Optional[str] = None
    custom_prompt: Optional[str] = None


@app.post("/api/command")
def api_command(req: CommandReq) -> dict[str, Any]:
    if req.preset:
        brain.preset = req.preset
        omni_brain.preset = req.preset
        reflex.phone_police_active = req.preset == "phone_police"
    if req.custom_prompt is not None:
        brain.custom_prompt = req.custom_prompt
        omni_brain.custom_prompt = req.custom_prompt
    if active_brain == "minicpm_omni":
        return omni_brain.inject_event(req.text, source="studio_text")
    return brain.handle_user_input(req.text, source="studio_text")


class SettingsReq(BaseModel):
    allow_walking: Optional[bool] = None
    output_target: Optional[str] = None
    voice: Optional[str] = None
    sensitivity: Optional[float] = None
    wake_word_only: Optional[bool] = None
    reflexes_enabled: Optional[bool] = None
    eye_contact_enabled: Optional[bool] = None
    auto_think_enabled: Optional[bool] = None
    free_will_roam: Optional[bool] = None
    follow_mode: Optional[bool] = None
    hud_enabled: Optional[bool] = None
    show_tof_dots: Optional[bool] = None
    preset: Optional[str] = None
    custom_prompt: Optional[str] = None


@app.post("/api/settings")
def api_settings(req: SettingsReq) -> dict[str, Any]:
    omni_needs_reload = False
    if req.allow_walking is not None:
        if duck.allow_walking != req.allow_walking:
            omni_needs_reload = True
        duck.allow_walking = req.allow_walking
    if req.output_target is not None:
        speaker.output_target = req.output_target
    if req.voice is not None:
        speaker.voice = req.voice
    if req.sensitivity is not None:
        mic.sensitivity = max(0.3, min(3.0, float(req.sensitivity)))
    if req.wake_word_only is not None:
        brain.wake_word_only = req.wake_word_only
    if req.reflexes_enabled is not None:
        reflex.reflexes_enabled = req.reflexes_enabled
    if req.eye_contact_enabled is not None:
        reflex.eye_contact_enabled = req.eye_contact_enabled
    if req.auto_think_enabled is not None:
        reflex.auto_think_enabled = req.auto_think_enabled
    if req.free_will_roam is not None:
        reflex.free_will_roam = req.free_will_roam
    if req.follow_mode is not None:
        reflex.set_follow_mode(req.follow_mode)
    if req.hud_enabled is not None:
        tracker.hud_enabled = req.hud_enabled
    if req.show_tof_dots is not None:
        tracker.show_tof_dots = req.show_tof_dots
    if req.preset is not None:
        if brain.preset != req.preset:
            omni_needs_reload = True
        brain.preset = req.preset
        omni_brain.preset = req.preset
        reflex.phone_police_active = req.preset == "phone_police"
    if req.custom_prompt is not None:
        if brain.custom_prompt != req.custom_prompt:
            omni_needs_reload = True
        brain.custom_prompt = req.custom_prompt
        omni_brain.custom_prompt = req.custom_prompt
    if omni_needs_reload and active_brain == "minicpm_omni" and omni_brain.running:
        omni_brain.reconnect()
    return {"ok": True}


@app.post("/api/memory/clear")
def api_clear_memory() -> dict[str, Any]:
    brain.history.clear()
    brain.recent_outcomes.clear()
    memory.clear()
    mood.annoyance = 0.0
    mood.boredom = 10.0
    if active_brain == "minicpm_omni" and omni_brain.running:
        omni_brain.reconnect()
    broadcast_event({"type": "info", "message": "Memory, rules, sightings & grudge reset!"})
    return {"ok": True}


class RuleRemoveReq(BaseModel):
    target: str = "all"


@app.post("/api/rules/remove")
def api_remove_rule(req: RuleRemoveReq) -> dict[str, Any]:
    removed = memory.remove_rule(req.target)
    return {"ok": True, "removed": removed, "rules": memory.list_rules()}


# ---- Direct Robot Controls ----

class ActionReq(BaseModel):
    kind: str
    value: Any = None


@app.post("/api/duck/action")
def api_duck_action(req: ActionReq) -> dict[str, Any]:
    try:
        if req.kind == "skill" and str(req.value) == "ground_pick":
            res = duck.ground_pick_with_beak()
        elif req.kind in ("emotion", "skill"):
            res = duck.do(str(req.value))
        elif req.kind == "sound":
            res = duck.sound(str(req.value))
        elif req.kind == "light":
            val = req.value or {}
            res = duck.flashlight(bool(val.get("on", True)), color=str(val.get("color", "white")))
        elif req.kind == "enable":
            res = duck.ensure_standing() if bool(req.value) else duck.enable(False)
        elif req.kind == "stop":
            brain.abort_current()
            omni_brain.abort_current()
            res = duck.stop()
        elif req.kind == "move":
            val = req.value or {}
            res = duck.move_burst(
                vx=float(val.get("vx", 0.0)),
                vy=float(val.get("vy", 0.0)),
                vyaw=float(val.get("vyaw", 0.0)),
                duration_s=float(val.get("duration_s", 0.7)),
                force=True,
            )
        elif req.kind == "turn":
            res = duck.turn_degrees(float(req.value or 90), force=True)
        elif req.kind == "stunt":
            threading.Thread(
                target=reflex.run_stunt,
                args=(str(req.value or "dance"), brain._abort_evt),
                daemon=True,
            ).start()
            res = {"started": str(req.value or "dance")}
        elif req.kind == "special_mode":
            val = req.value or {}
            mode_name = str(val.get("mode", ""))
            on = bool(val.get("on", True))
            if mode_name == "theremin":
                res = duck.set_theremin(on)
            elif mode_name == "laser_chase":
                res = duck.set_laser_track(on)
            elif mode_name == "soccer":
                res = duck.set_soccer(on, autonomous=on)
            elif mode_name == "wander":
                res = duck.set_native_autonomy(on)
            else:
                # Turn off all special modes cleanly
                duck.set_theremin(False)
                duck.set_laser_track(False)
                duck.set_soccer(False, autonomous=False)
                duck.set_native_autonomy(False)
                res = {"all_off": True}
        elif req.kind == "speak_test":
            dur = speaker.speak(str(req.value or "Quack! Living Robot version two is alive!"))
            res = {"duration_s": round(dur, 2)}
        else:
            return {"ok": False, "error": f"unknown kind {req.kind}"}
        broadcast_event({"type": "duck_manual", "kind": req.kind, "value": req.value})
        return {"ok": True, "result": res}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.websocket("/ws/events")
async def ws_events(ws: WebSocket) -> None:
    await ws.accept()
    _ui_clients.add(ws)
    try:
        for ev in _event_log[-20:]:
            await ws.send_text(json.dumps(ev))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ui_clients.discard(ws)


# ---- Living Robot v2 Studio UI ----

STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ChoCho Living Robot v2</title>
<style>
  :root {
    --bg: #0b0d13; --card: #141824; --border: #252c3e;
    --text: #f3f6fc; --muted: #8a95ae; --accent: #ffcf33;
    --green: #32d583; --red: #f97066; --cyan: #38bdf8; --purple: #c084fc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", Inter, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; padding: 13px 22px; border-bottom: 1px solid var(--border); background: #0f121b; }
  .brand { font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12.5px; }
  .pill { padding: 5px 11px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); display: flex; align-items: center; gap: 6px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.live { background: var(--red); box-shadow: 0 0 8px var(--red); animation: pulse 1.0s infinite; }
  .dot.think { background: var(--cyan); box-shadow: 0 0 8px var(--cyan); animation: pulse .7s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }

  main { display: grid; grid-template-columns: 1.38fr 1fr; gap: 18px; padding: 18px 22px; max-width: 1520px; margin: 0 auto; }
  @media (max-width: 1000px) { main { grid-template-columns: 1fr; } }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .card h2 { margin: 0 0 11px; font-size: 12.5px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }

  .video-wrap { position: relative; border-radius: 12px; overflow: hidden; background: #000; aspect-ratio: 16/9; border: 1px solid var(--border); }
  .video-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .overlay-top { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 8px; pointer-events: none; }
  .badge { background: rgba(11,13,19,.80); backdrop-filter: blur(8px); padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid rgba(255,255,255,.12); }
  .heard-bar { position: absolute; bottom: 80px; left: 14px; right: 14px; text-align: center; font-size: 14px; font-weight: 600; color: #7dd3fc; text-shadow: 0 2px 6px #000; }
  .caption-box { position: absolute; bottom: 12px; left: 12px; right: 12px; background: rgba(0,0,0,.80); backdrop-filter: blur(10px); border: 1px solid rgba(255,207,51,.38); border-radius: 12px; padding: 10px 14px; font-size: 19px; font-weight: 700; text-align: center; color: #fff; min-height: 52px; display: flex; align-items: center; justify-content: center; }

  .meter-row { display: grid; grid-template-columns: 110px 1fr 75px; align-items: center; gap: 10px; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .meter { height: 8px; background: #0b0d13; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .meter-fill { height: 100%; width: 0%; transition: width .12s; }

  .mood-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
  .mood-box { background: #0f131e; border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; font-size: 12px; }

  .presets { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-bottom: 10px; }
  .preset-btn { background: #1b2131; border: 1px solid var(--border); color: var(--text); padding: 9px 10px; border-radius: 10px; cursor: pointer; font-size: 12.5px; font-weight: 600; text-align: left; }
  .preset-btn:hover { border-color: var(--accent); }
  .preset-btn.active { background: rgba(255,207,51,.14); border-color: var(--accent); color: var(--accent); }

  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 10px; }
  button { background: #21283b; color: var(--text); border: 1px solid var(--border); padding: 8px 12px; border-radius: 10px; cursor: pointer; font-weight: 600; font-size: 12.5px; }
  button:hover { border-color: #4b5675; background: #283149; }
  button.primary { background: var(--accent); color: #111; border-color: var(--accent); }
  button.danger { background: rgba(249,112,102,.18); color: #ff9c94; border-color: rgba(249,112,102,.5); }
  button.good { background: rgba(50,213,131,.18); color: #6ef0ad; border-color: rgba(50,213,131,.45); }

  textarea, input[type=text], select { width: 100%; background: #0d1018; color: var(--text); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; font-size: 13px; font-family: inherit; }
  .grid-btns { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .grid-btns button { padding: 7px 4px; font-size: 11.5px; }
  .dpad { display: grid; grid-template-columns: repeat(3, 60px); gap: 6px; justify-content: center; margin: 10px 0 4px; }
  .log { height: 195px; overflow-y: auto; background: #090b10; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: #b7c2d9; line-height: 1.55; }
  .tool-chip { display: inline-block; background: rgba(192,132,252,.16); color: #d8b4fe; border: 1px solid rgba(192,132,252,.35); padding: 1px 6px; border-radius: 6px; margin-right: 4px; }
  .reflex-chip { display: inline-block; background: rgba(50,213,131,.16); color: #6ef0ad; border: 1px solid rgba(50,213,131,.35); padding: 1px 6px; border-radius: 6px; margin-right: 4px; }
  label.toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; cursor: pointer; }
</style>
</head>
<body>
<header>
  <div class="brand">🦆 ChoCho Living Robot v2 <span style="font-size:12px;color:var(--muted);font-weight:500;">Gemma 4 E4B (Audio+Vision) · 58 FPS YOLOWorld · Silero VAD</span></div>
  <div class="pills">
    <div class="pill"><span id="dot-robot" class="dot"></span><span id="txt-robot">ChoCho...</span></div>
    <div class="pill"><span id="dot-llm" class="dot"></span><span id="txt-llm">Gemma 4 E4B...</span></div>
    <div class="pill"><span id="dot-mic" class="dot"></span><span id="txt-mic">Silero VAD: Off</span></div>
    <div class="pill"><span id="dot-reflex" class="dot"></span><span id="txt-reflex">Reflex: standby</span></div>
  </div>
</header>

<main>
  <div style="display:flex;flex-direction:column;gap:15px;">
    <div class="card">
      <h2>
        <span>ChoCho Head-Cam POV + 3D Floor-Ray HUD <span style="font-weight:400;text-transform:none;color:var(--accent);">(Click image to look!)</span></span>
        <span id="tof-readout" style="font-family:monospace;color:var(--cyan);">ToF: --</span>
      </h2>
      <div class="video-wrap" style="cursor:crosshair;" onclick="clickToLook(event)">
        <img id="pov-img" src="/api/camera.mjpeg" alt="ChoCho POV" />
        <div class="overlay-top">
          <div id="pov-state" class="badge">● STANDBY</div>
          <div id="pov-yolo" class="badge">YOLO: warming up...</div>
        </div>
        <div id="heard-bar" class="heard-bar"></div>
        <div id="caption" class="caption-box">Click “🎙️ Start Living Voice” or “🎤 Browser Mic” and talk to ChoCho!</div>
      </div>

      <div class="meter-row">
        <span>Silero Voice Prob</span>
        <div class="meter"><div id="vad-bar" class="meter-fill" style="background:linear-gradient(90deg,var(--cyan),var(--green))"></div></div>
        <span id="vad-label" style="text-align:right;">0%</span>
      </div>
      <div class="meter-row">
        <span>ChoCho Head Mic</span>
        <div class="meter"><div id="mic-bar" class="meter-fill" style="background:linear-gradient(90deg,var(--green),var(--accent),var(--red))"></div></div>
        <span id="mic-label" style="text-align:right;">stopped</span>
      </div>

      <div class="row" style="padding:10px;background:#0f131e;border:1px solid var(--border);border-radius:10px;">
        <b style="font-size:12px;color:var(--accent);">🧠 Brain Engine:</b>
        <select id="brain-select" style="width:auto;" onchange="applyBrainSwitch()">
          <option value="gemma4">🧠 Gemma 4 E4B (Local Turn-Based)</option>
          <option value="minicpm_omni">⚡ MiniCPM-o 5.5 (Full-Duplex 1Hz Pet)</option>
        </select>
        <select id="omni-voice-select" style="width:auto;" onchange="applyBrainSwitch()">
          <option value="native">🗣️ Native MiniCPM Voice (24kHz)</option>
          <option value="kokoro">🦆 ChoCho Kokoro Voice</option>
        </select>
        <input id="omni-url" type="text" placeholder="ws://host:19095/backend" style="flex:1;min-width:210px;" />
        <button class="primary" onclick="applyBrainSwitch()">⚡ Apply</button>
        <span id="omni-meta" style="font-size:11.5px;color:var(--cyan);"></span>
      </div>

      <div class="row">
        <button class="primary" onclick="startVoice()">🎙️ Start Duck Head Mic (SSH)</button>
        <button id="btn-bmic" class="good" onclick="toggleBrowserMic()">🎤 Talk via Browser/Phone (No Pin)</button>
        <button class="danger" onclick="stopVoice()">■ Stop Duck Mic</button>
        <button id="btn-follow" class="good" onclick="toggleFollow()">🐤 Follow Me: OFF</button>
      </div>

      <div class="row">
        <label class="toggle"><input id="chk-walk" type="checkbox" checked onchange="updateSettings()" /> 🏃 Floor Mode</label>
        <label class="toggle"><input id="chk-think" type="checkbox" checked onchange="updateSettings()" /> 🧠 Auto-Think Mind</label>
        <label class="toggle"><input id="chk-eye" type="checkbox" checked onchange="updateSettings()" /> 👁️ Live Eye Contact</label>
        <label class="toggle"><input id="chk-reflex" type="checkbox" checked onchange="updateSettings()" /> ⚡ Pickup/Fall/Hand Reflexes</label>
        <label class="toggle"><input id="chk-roam" type="checkbox" onchange="updateSettings()" /> 🧭 Free-Will Roam</label>
        <label class="toggle"><input id="chk-wake" type="checkbox" onchange="updateSettings()" /> 🗣️ Wake-Word ("ChoCho")</label>
        <label class="toggle"><input id="chk-hud" type="checkbox" checked onchange="updateSettings()" /> 🎯 Vision HUD</label>
        <label class="toggle"><input id="chk-tof" type="checkbox" checked onchange="updateSettings()" /> 📡 3D ToF Dots</label>
      </div>

      <div class="row">
        <select id="output-target" style="width:auto;" onchange="updateSettings()">
          <option value="duck">🦆 ChoCho Speaker + Beak Lip-Sync</option>
          <option value="both">🦆+🔊 ChoCho + Mac Speakers</option>
          <option value="mac">🔊 Mac Speakers + ChoCho Beak</option>
          <option value="quacks_only">🐥 Native Duck Quacks Only</option>
        </select>
        <select id="voice-select" style="width:auto;" onchange="updateSettings()"></select>
        <label class="toggle" style="font-size:12px;">Mic Gain
          <input id="mic-sens" type="range" min="0.4" max="2.5" step="0.1" value="1.1" onchange="updateSettings()" style="width:80px;" />
        </label>
        <button onclick="duckAct('speak_test', 'Quack! Living robot version two is awake!')">🔊 Test Speaker</button>
      </div>
    </div>

    <div class="card">
      <h2>Direct Brain Command &amp; Viral Stunt Triggers</h2>
      <div style="display:flex;gap:8px;">
        <input id="cmd-input" type="text" placeholder="e.g. Kick that beer can! / Follow me! / Rate my outfit!" onkeydown="if(event.key==='Enter') sendCmd()" />
        <button class="primary" style="white-space:nowrap;" onclick="sendCmd()">🧠 Send</button>
        <button onclick="clearMem()">🧹 Reset Mood/Mem</button>
      </div>
      <div class="row">
        <button onclick="duckAct('stunt', 'dance')">💃 Wall-E Dance</button>
        <button onclick="duckAct('stunt', 'tantrum')">😤 Tantrum</button>
        <button onclick="duckAct('stunt', 'peekaboo')">🙈 Peekaboo</button>
        <button onclick="duckAct('stunt', 'investigate')">🔍 Investigate</button>
        <button onclick="duckAct('stunt', 'celebrate')">🎉 Celebrate</button>
      </div>
      <div class="row">
        <button class="good" onclick="duckAct('special_mode', {mode:'theremin', on:true})">🎵 Hand Theremin (50Hz)</button>
        <button class="good" onclick="duckAct('special_mode', {mode:'laser_chase', on:true})">🔴 Laser Chase (50Hz)</button>
        <button class="good" onclick="duckAct('special_mode', {mode:'soccer', on:true})">⚽ Native Soccer (50Hz)</button>
        <button onclick="duckAct('special_mode', {mode:'off', on:false})">⏹️ Stop 50Hz Modes</button>
        <button onclick="quickCmd('Rate whatever is in front of you from 1 to 10!')">🔥 Judge This</button>
      </div>
    </div>

    <div class="card">
      <h2>Live Reflex &amp; Brain Timeline</h2>
      <div id="log" class="log"></div>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:15px;">
    <div class="card">
      <h2>
        <span>⚡ Zero-Pin-Press Connection (Port 9443)</span>
        <span id="native-badge" style="font-size:11px;color:var(--cyan);">not set</span>
      </h2>
      <div style="display:flex;flex-direction:column;gap:7px;">
        <div style="display:flex;gap:6px;">
          <input id="native-host" type="text" placeholder="MicroDuck IP (e.g. 192.168.1.50)" value="" style="flex:1;" />
          <button class="primary" onclick="saveNativeConfig()" style="white-space:nowrap;">⚡ Connect</button>
        </div>
        <input id="native-code" type="password" placeholder="Factory QR card code: md1:duck-xxxx:64-hex-chars..." />
        <div style="font-size:11.5px;color:var(--muted);">
          Enter once from the Pollen card in ChoCho’s box → saves to local <code>.env</code> and connects automatically at boot with <b>no 5s pinhole press</b>!
        </div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>ChoCho Mood, Grudge &amp; Beak Grip</span>
        <span id="mood-label" style="color:var(--accent);font-weight:700;">curious</span>
      </h2>
      <div class="mood-grid">
        <div class="mood-box">⚡ Energy: <b id="m-energy">85%</b></div>
        <div class="mood-box">🥱 Boredom: <b id="m-bored">15%</b></div>
        <div class="mood-box">💢 Grudge: <b id="m-annoy">0%</b></div>
      </div>
      <div id="m-event" style="margin-top:8px;font-size:12px;color:var(--muted);">Recent: woke up fresh</div>
      <div id="beak-status" style="margin-top:5px;font-size:12px;color:var(--cyan);">🤏 Beak: empty</div>
      <div id="rules-box" style="margin-top:8px;font-size:12px;color:var(--muted);"></div>
    </div>

    <div class="card">
      <h2>Personality Presets</h2>
      <div id="presets" class="presets"></div>
      <textarea id="custom-prompt" rows="2" placeholder="Optional custom persona instructions..." onchange="updateSettings()"></textarea>
    </div>

    <div class="card">
      <h2>Power, Skills &amp; Emergency Override</h2>
      <div class="row" style="margin-top:0;">
        <button class="good" onclick="duckAct('enable', true)">🟢 Stand Up</button>
        <button onclick="duckAct('skill', 'sit_toggle')">🪑 Sit / Stand</button>
        <button class="danger" onclick="duckAct('stop', {})">🛑 STOP</button>
        <button onclick="duckAct('sound', 'chirp')">🦆 Quack</button>
      </div>
      <div class="row">
        <button onclick="duckAct('skill', 'kick_left')">🦵 Kick L</button>
        <button onclick="duckAct('skill', 'kick_right')">🦵 Kick R</button>
        <button onclick="duckAct('skill', 'ground_pick')">🤏 Beak Pick</button>
        <button onclick="duckAct('skill', 'flamingo')">🦩 Flamingo</button>
        <button onclick="duckAct('turn', 180)">🔄 Turn 180°</button>
        <button onclick="duckAct('light', {on:true,color:'red'})">🔴</button>
        <button onclick="duckAct('light', {on:true,color:'green'})">🟢</button>
        <button onclick="duckAct('light', {on:true,color:'cyan'})">🔵</button>
        <button onclick="duckAct('light', {on:false,color:'white'})">⚫</button>
      </div>
      <div class="dpad">
        <div></div>
        <button onclick="duckAct('move', {vx:0.24, vy:0, vyaw:0, duration_s:0.8})">▲</button>
        <div></div>
        <button onclick="duckAct('turn', 45)">↺</button>
        <button onclick="duckAct('stop', {})">■</button>
        <button onclick="duckAct('turn', -45)">↻</button>
        <div></div>
        <button onclick="duckAct('move', {vx:-0.16, vy:0, vyaw:0, duration_s:0.7})">▼</button>
        <div></div>
      </div>
    </div>

    <div class="card">
      <h2>13 Built-In Emotions</h2>
      <div id="emotions" class="grid-btns"></div>
    </div>
  </div>
</main>

<script>
let selectedPreset = 'autonomous_pet';
let followOn = false;

function addLog(html) {
  const el = document.getElementById('log');
  const t = new Date().toLocaleTimeString();
  el.innerHTML += `<div><span style="color:#64748b">[${t}]</span> ${html}</div>`;
  el.scrollTop = el.scrollHeight;
}

async function api(path, body) {
  const opts = body !== undefined ? { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  return await r.json();
}

async function refreshStatus() {
  try {
    const s = await api('/api/status');
    document.getElementById('dot-robot').className = 'dot ' + (s.robot_ok ? 'ok' : '');
    const tTag = s.transport === 'native_9443' ? ' ⚡9443' : (s.transport === 'ssh_tunnel' ? ' 🔐SSH' : '');
    document.getElementById('txt-robot').textContent = s.robot_ok ? `ChoCho: ${s.battery}% (${s.posture})${tTag}` : 'ChoCho: offline';
    document.getElementById('native-badge').textContent = s.native_connected
      ? `CONNECTED (${s.native_robot_id})`
      : (s.native_configured ? `retrying: ${s.native_error || '...'}` : 'not configured');
    if (s.native_host && !document.activeElement.id?.startsWith('native-')) {
      document.getElementById('native-host').value = s.native_host;
    }
    if (s.beak_grip) {
      document.getElementById('beak-status').textContent = s.beak_grip.holds
        ? `🤏 Beak: HOLDING OBJECT! (gap ${s.beak_grip.gap_deg}°)`
        : `🤏 Beak: empty (open ${Math.round((s.beak_grip.opening || 0) * 100)}%)`;
    }

    document.getElementById('dot-llm').className = 'dot ' + (s.llm_ok ? 'ok' : '');
    const brainTag = s.active_brain === 'minicpm_omni'
      ? (s.omni_connected ? `MiniCPM-o 5.5: LIVE (${s.latency_ms || 0}ms/unit)` : `MiniCPM-o 5.5: ${s.omni_status}`)
      : (s.gemma_ok ? `Gemma 4 E4B: ready${s.latency_ms ? ' (' + s.latency_ms + 'ms)' : ''}` : 'Gemma 4 E4B: offline');
    document.getElementById('txt-llm').textContent = brainTag;
    const bSel = document.getElementById('brain-select');
    if (bSel && document.activeElement !== bSel) bSel.value = s.active_brain || 'gemma4';
    const ovSel = document.getElementById('omni-voice-select');
    if (ovSel && document.activeElement !== ovSel) ovSel.value = s.omni_voice_mode || 'native';
    const oUrl = document.getElementById('omni-url');
    if (oUrl && !oUrl.value && s.omni_url && document.activeElement !== oUrl) oUrl.value = s.omni_url;
    const oMeta = document.getElementById('omni-meta');
    if (oMeta) {
      oMeta.textContent = s.active_brain === 'minicpm_omni'
        ? (s.omni_connected ? `🟢 LIVE · kv=${s.omni_kv || 0} · units=${s.omni_units || 0}` : `⏳ ${s.omni_status}${s.omni_error ? ': ' + s.omni_error : ''}`)
        : (s.omni_ok ? 'Tank 19095 ready' : 'Tank 19095 offline');
    }

    document.getElementById('dot-mic').className = 'dot ' + (s.mic_running ? (s.mic_state === 'hearing' ? 'live' : 'ok') : '');
    document.getElementById('txt-mic').textContent = s.mic_running ? `Silero VAD: ${s.mic_state}` : 'Silero VAD: Off';
    document.getElementById('mic-label').textContent = s.mic_state;
    document.getElementById('mic-bar').style.width = Math.min(100, Math.round((s.mic_rms || 0) * 26000)) + '%';

    const vp = Math.round((s.vad_prob || 0) * 100);
    document.getElementById('vad-bar').style.width = vp + '%';
    document.getElementById('vad-label').textContent = vp + '%';

    document.getElementById('dot-reflex').className = 'dot ' + (s.brain_busy ? 'think' : (s.robot_ok ? 'ok' : ''));
    document.getElementById('txt-reflex').textContent = `Body: ${s.brain_busy ? s.brain_status : s.reflex_behavior}`;
    document.getElementById('pov-state').textContent = s.brain_busy ? `🧠 ${s.brain_status.toUpperCase()}` : `● ${s.reflex_behavior.toUpperCase()}`;
    document.getElementById('pov-yolo').textContent = `YOLO ${s.yolo_fps || 0}fps: ${s.yolo_sees}`;

    if (s.tof && s.tof.ok) {
      document.getElementById('tof-readout').textContent = `ToF L:${s.tof.left_cm ?? '-'}cm  C:${s.tof.center_cm ?? '-'}cm  R:${s.tof.right_cm ?? '-'}cm`;
    }

    if (s.mood) {
      document.getElementById('mood-label').textContent = s.mood.mood;
      document.getElementById('m-energy').textContent = s.mood.energy + '%';
      document.getElementById('m-bored').textContent = s.mood.boredom + '%';
      document.getElementById('m-annoy').textContent = s.mood.annoyance + '%';
      document.getElementById('m-event').textContent = 'Recent: ' + s.mood.last_event;
    }

    followOn = !!s.follow_mode;
    document.getElementById('btn-follow').textContent = followOn ? '🐤 Follow Me: ON' : '🐤 Follow Me: OFF';
    document.getElementById('chk-walk').checked = !!s.allow_walking;
    document.getElementById('chk-think').checked = !!s.auto_think_enabled;
    document.getElementById('chk-eye').checked = !!s.eye_contact_enabled;

    const rBox = document.getElementById('rules-box');
    const rules = s.watch_rules || [];
    if (rules.length) {
      rBox.innerHTML = '<div style="margin-bottom:4px;color:var(--text);">👀 <b>Taught Rules:</b></div>' + rules.map(r =>
        `<span class="pill" style="display:inline-flex;margin:2px 4px 2px 0;">IF ${r.target} → <b>${r.reaction}</b> <a href="#" onclick="removeRule('${r.target.replace(/'/g, '')}');return false;" style="color:var(--red);text-decoration:none;margin-left:4px;">×</a></span>`
      ).join('');
    } else {
      rBox.innerHTML = '<span>👀 Taught Rules: <i>none (say "if you see a beer can, kick it")</i></span>';
    }
    document.getElementById('chk-reflex').checked = !!s.reflexes_enabled;
    document.getElementById('chk-roam').checked = !!s.free_will_roam;
    document.getElementById('chk-wake').checked = !!s.wake_word_only;
    document.getElementById('chk-hud').checked = !!s.hud_enabled;
    document.getElementById('chk-tof').checked = !!s.show_tof_dots;

    const pWrap = document.getElementById('presets');
    if (!pWrap.children.length && s.presets) {
      for (const [k, v] of Object.entries(s.presets)) {
        const b = document.createElement('button');
        b.className = 'preset-btn' + (k === selectedPreset ? ' active' : '');
        b.dataset.key = k;
        b.innerHTML = `${v.emoji} ${v.name}`;
        b.onclick = () => selectPreset(k);
        pWrap.appendChild(b);
      }
    }
    const vSel = document.getElementById('voice-select');
    if (!vSel.children.length && s.voices) {
      for (const [id, label] of s.voices) {
        const opt = document.createElement('option');
        opt.value = id; opt.textContent = `🗣️ ${label}`;
        if (id === s.voice) opt.selected = true;
        vSel.appendChild(opt);
      }
    }
    const eWrap = document.getElementById('emotions');
    if (!eWrap.children.length && s.emotions) {
      for (const em of s.emotions) {
        const b = document.createElement('button');
        b.textContent = em;
        b.onclick = () => duckAct('emotion', em);
        eWrap.appendChild(b);
      }
    }
  } catch (e) {}
}

function selectPreset(key) {
  selectedPreset = key;
  for (const b of document.querySelectorAll('.preset-btn')) b.classList.toggle('active', b.dataset.key === key);
  updateSettings();
  addLog(`Switched personality → <b>${key}</b>`);
}

async function applyBrainSwitch() {
  const backend = document.getElementById('brain-select').value;
  const server_url = document.getElementById('omni-url').value.trim();
  const voice_mode = document.getElementById('omni-voice-select').value;
  const res = await api('/api/brain/switch', { backend, server_url, voice_mode });
  if (res.ok) {
    addLog(`🔄 Brain → <b>${res.active_brain}</b> (${res.omni_voice_mode})`);
    if (res.active_brain === 'minicpm_omni') {
      document.getElementById('caption').textContent = '⚡ MiniCPM-o 5.5 Full-Duplex LIVE — watching & listening continuously!';
    }
  } else {
    addLog(`❌ <span style="color:#f97066">${res.error}</span>`);
  }
}

async function startVoice() {
  addLog(`Starting Silero Neural VAD + Gemma 4 E4B Native Audio+Vision...`);
  document.getElementById('caption').textContent = '🎙️ Listening through ChoCho’s head mic — talk naturally!';
  await api('/api/voice/start', {
    preset: selectedPreset,
    custom_prompt: document.getElementById('custom-prompt').value,
    output_target: document.getElementById('output-target').value,
    voice: document.getElementById('voice-select').value || 'am_puck',
    sensitivity: parseFloat(document.getElementById('mic-sens').value),
    wake_word_only: document.getElementById('chk-wake').checked,
  });
}

async function stopVoice() {
  await api('/api/voice/stop', {});
  addLog('Stopped head mic listener.');
}

async function toggleFollow() {
  followOn = !followOn;
  await api('/api/settings', { follow_mode: followOn });
  addLog(followOn ? '🐤 Follow Me mode ON!' : '🐤 Follow Me mode OFF.');
}

async function updateSettings() {
  await api('/api/settings', {
    allow_walking: document.getElementById('chk-walk').checked,
    auto_think_enabled: document.getElementById('chk-think').checked,
    eye_contact_enabled: document.getElementById('chk-eye').checked,
    reflexes_enabled: document.getElementById('chk-reflex').checked,
    free_will_roam: document.getElementById('chk-roam').checked,
    wake_word_only: document.getElementById('chk-wake').checked,
    hud_enabled: document.getElementById('chk-hud').checked,
    show_tof_dots: document.getElementById('chk-tof').checked,
    output_target: document.getElementById('output-target').value,
    voice: document.getElementById('voice-select').value || 'am_puck',
    sensitivity: parseFloat(document.getElementById('mic-sens').value),
    preset: selectedPreset,
    custom_prompt: document.getElementById('custom-prompt').value,
  });
}

async function sendCmd() {
  const txt = document.getElementById('cmd-input').value.trim();
  if (!txt) return;
  document.getElementById('cmd-input').value = '';
  await quickCmd(txt);
}

async function quickCmd(txt) {
  document.getElementById('heard-bar').textContent = `You: "${txt}"`;
  document.getElementById('caption').textContent = '🧠 Gemma 4 E4B thinking...';
  await api('/api/command', { text: txt, preset: selectedPreset, custom_prompt: document.getElementById('custom-prompt').value });
}

async function clearMem() {
  await api('/api/memory/clear', {});
}

async function removeRule(target) {
  await api('/api/rules/remove', { target });
}

async function duckAct(kind, value) {
  const res = await api('/api/duck/action', { kind, value });
  addLog(`Manual <b>${kind}</b>(${JSON.stringify(value)}) → ${res.ok ? 'ok' : res.error}`);
}

async function saveNativeConfig() {
  const host = document.getElementById('native-host').value.trim();
  const setup_code = document.getElementById('native-code').value.trim();
  const res = await api('/api/native/config', { host, setup_code });
  if (res.ok) {
    document.getElementById('native-code').value = '';
    addLog(`⚡ Saved Zero-Pin-Press config for <b>${res.robot_id || host}</b>!`);
  } else {
    addLog(`❌ <span style="color:#f97066">${res.error}</span>`);
  }
}

async function clickToLook(ev) {
  const img = document.getElementById('pov-img');
  const rect = img.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  await api('/api/duck/look_at', { x, y });
}

// Browser/Phone 16 kHz WAV Recorder (works with ZERO SSH / ZERO 5s pinhole press!)
let bRecActive = false, bCtx = null, bStream = null, bProc = null, bChunks = [];
function encodeWav16k(float32Arr, inRate) {
  const ratio = inRate / 16000;
  const outLen = Math.floor(float32Arr.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const s = Math.max(-1, Math.min(1, float32Arr[Math.floor(i * ratio)] || 0));
    pcm[i] = s < 0 ? s * 32768 : s * 32767;
  }
  const buf = new ArrayBuffer(44 + pcm.byteLength);
  const v = new DataView(buf);
  const wr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  wr(0, 'RIFF'); v.setUint32(4, 36 + pcm.byteLength, true); wr(8, 'WAVE');
  wr(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  wr(36, 'data'); v.setUint32(40, pcm.byteLength, true);
  new Uint8Array(buf, 44).set(new Uint8Array(pcm.buffer));
  return buf;
}

async function toggleBrowserMic() {
  const btn = document.getElementById('btn-bmic');
  if (!bRecActive) {
    try {
      bStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      bCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = bCtx.createMediaStreamSource(bStream);
      bProc = bCtx.createScriptProcessor(4096, 1, 1);
      bChunks = [];
      bProc.onaudioprocess = (e) => { bChunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
      src.connect(bProc); bProc.connect(bCtx.destination);
      bRecActive = true;
      btn.textContent = '⏹️ Send Voice to ChoCho';
      btn.className = 'danger';
      document.getElementById('caption').textContent = '🎤 Recording from browser/phone mic — click again to send!';
    } catch (err) {
      addLog(`❌ Browser mic error: ${err.message}`);
    }
  } else {
    bRecActive = false;
    btn.textContent = '🎤 Talk via Browser/Phone (No Pin)';
    btn.className = 'good';
    const sr = bCtx.sampleRate;
    bProc.disconnect(); bStream.getTracks().forEach(t => t.stop()); bCtx.close();
    const total = bChunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(total);
    let off = 0; for (const c of bChunks) { merged.set(c, off); off += c.length; }
    const wav = encodeWav16k(merged, sr);
    document.getElementById('caption').textContent = '🧠 Gemma 4 E4B listening to your clip...';
    await fetch('/api/voice/upload', { method: 'POST', headers: {'Content-Type': 'audio/wav'}, body: wav });
  }
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/events`);
  ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === 'stt') {
      document.getElementById('heard-bar').textContent = `🎙️ You: "${ev.text}"`;
      addLog(`🎙️ <span style="color:#7dd3fc">Gemma heard (${ev.stt_ms}ms):</span> "${ev.text}"`);
    } else if (ev.type === 'reflex') {
      document.getElementById('caption').textContent = ev.text;
      addLog(`<span class="reflex-chip">REFLEX:${ev.name}</span> ${ev.text}`);
    } else if (ev.type === 'tool_start') {
      addLog(`⚡ <span class="tool-chip">${ev.name}</span> ${JSON.stringify(ev.args)}`);
    } else if (ev.type === 'speak') {
      document.getElementById('caption').textContent = ev.text;
      addLog(`🦆 <b style="color:#ffcf33">ChoCho:</b> ${ev.text}`);
    } else if (ev.type === 'turn_complete') {
      addLog(`✅ Done in ${ev.total_ms}ms (${(ev.tools||[]).length} actions)`);
    } else if (ev.type === 'info') {
      addLog(`ℹ️ ${ev.message}`);
    } else if (ev.type === 'error') {
      addLog(`❌ <span style="color:#f97066">${ev.message}</span>`);
    }
  };
  ws.onclose = () => setTimeout(connectWs, 2000);
}

connectWs();
refreshStatus();
setInterval(refreshStatus, 700);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return STUDIO_HTML


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
