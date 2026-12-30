"""Zero-Pin-Press Native MicroDuck LAN Link (Port 9443 Noise NNpsk0 + WebRTC).

Connects directly to ChoCho's built-in LAN gateway on TCP port 9443 using the factory
setup card code (`md1:<robot_id>:<64-hex-psk>`) — NO 5-second RESET pinhole press and
NO SSH required for driving, 15 Hz telemetry, 30 FPS live camera video, or 8x8 ToF depth!

Zero modifications to ChoCho's internal files or settings.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from dotenv import dotenv_values
from noise.connection import NoiseConnection
from websockets.client import ClientProtocol
from websockets.frames import Opcode
from websockets.http11 import Response
from websockets.protocol import State
from websockets.uri import parse_uri

logger = logging.getLogger("native_link")

ENV_PATH = Path(__file__).resolve().parent / ".env"
GATEWAY_PORT = 9443
SSH_WEBRTC_URL = "ws://127.0.0.1:18443"
MAX_RECORD = 16 * 1024
NOISE_PATTERN = b"Noise_NNpsk0_25519_ChaChaPoly_SHA256"
CLIENT_PROOF = b"microduck client confirmed v1"
ROBOT_PROOF = b"microduck robot confirmed v1"
API_VERSION = 79
SETUP_RE = re.compile(r"^md1:([A-Za-z0-9_-]{1,128}):([a-fA-F0-9]{64})$")


def parse_setup_code(setup_code: str) -> Optional[tuple[str, bytes]]:
    """Validate and parse `md1:<robot_id>:<64-hex-psk>` -> (robot_id, psk_bytes)."""
    m = SETUP_RE.fullmatch((setup_code or "").strip())
    if not m:
        return None
    return m.group(1), bytes.fromhex(m.group(2))


def load_native_config() -> dict[str, str]:
    """Load DUCK_HOST and DUCK_SETUP_CODE from environment or local .env."""
    file_vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    host = (os.environ.get("DUCK_HOST") or file_vals.get("DUCK_HOST") or "").strip()
    code = (os.environ.get("DUCK_SETUP_CODE") or file_vals.get("DUCK_SETUP_CODE") or "").strip()
    return {"host": host, "setup_code": code}


def save_native_config(host: str, setup_code: str) -> None:
    """Persist DUCK_HOST and DUCK_SETUP_CODE to local .env (mode 0600)."""
    existing = dict(dotenv_values(ENV_PATH)) if ENV_PATH.exists() else {}
    existing["DUCK_HOST"] = host.strip()
    existing["DUCK_SETUP_CODE"] = setup_code.strip()
    lines = [f"{k}={v}" for k, v in existing.items() if v is not None]
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_PATH, 0o600)
    except OSError:
        pass


def build_noise_initiator(robot_id: str, psk: bytes) -> NoiseConnection:
    nc = NoiseConnection.from_name(NOISE_PATTERN)
    nc.set_as_initiator()
    nc.set_psks(psk=psk)
    nc.set_prologue(f"microduck-ble-auth-v1:{robot_id}".encode("utf-8"))
    nc.start_handshake()
    return nc


async def _read_record(reader: asyncio.StreamReader) -> bytes:
    size = int.from_bytes(await reader.readexactly(2), "big")
    if not (0 < size <= MAX_RECORD):
        raise ConnectionError(f"Invalid Noise record size {size}")
    return await reader.readexactly(size)


async def _write_record(writer: asyncio.StreamWriter, data: bytes) -> None:
    if not (0 < len(data) <= MAX_RECORD):
        raise ConnectionError(f"Invalid outgoing Noise record size {len(data)}")
    writer.write(len(data).to_bytes(2, "big") + data)
    await writer.drain()


async def _authenticate(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    robot_id: str,
    psk: bytes,
) -> NoiseConnection:
    nc = build_noise_initiator(robot_id, psk)
    await _write_record(writer, nc.write_message())
    if nc.read_message(await _read_record(reader)):
        raise ConnectionError("Unexpected Noise handshake payload")
    await _write_record(writer, nc.encrypt(CLIENT_PROOF))
    if nc.decrypt(await _read_record(reader)) != ROBOT_PROOF:
        raise ConnectionError("Robot gateway confirmation failed — check setup code!")
    return nc


class _NoiseSignaller:
    """WebSocket signaller tunneled over the authenticated Noise TCP stream."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, nc: NoiseConnection):
        self.reader = reader
        self.writer = writer
        self.nc = nc
        self.ws = ClientProtocol(parse_uri("ws://127.0.0.1:8443/"))
        self.events: list[Any] = []
        self.frame = bytearray()

    async def flush(self) -> None:
        chunk_max = MAX_RECORD - 16
        for block in self.ws.data_to_send():
            for start in range(0, len(block), chunk_max):
                await _write_record(self.writer, self.nc.encrypt(block[start : start + chunk_max]))

    async def _recv_event(self) -> Any:
        while not self.events:
            block = await _read_record(self.reader)
            self.ws.receive_data(self.nc.decrypt(block))
            self.events.extend(self.ws.events_received())
            await self.flush()
            if self.ws.state in (State.CLOSED, State.CLOSING):
                raise ConnectionError("Signaller closed")
        return self.events.pop(0)

    async def open(self) -> None:
        self.ws.send_request(self.ws.connect())
        await self.flush()
        reply = await self._recv_event()
        if not isinstance(reply, Response) or reply.status_code != 101 or self.ws.state != State.OPEN:
            raise ConnectionError("WebRTC signalling upgrade failed")

    async def send(self, payload: dict[str, Any]) -> None:
        self.ws.send_text(json.dumps(payload).encode("utf-8"))
        await self.flush()

    async def message(self) -> dict[str, Any]:
        while True:
            ev = await self._recv_event()
            if not hasattr(ev, "opcode") or ev.opcode not in (Opcode.TEXT, Opcode.BINARY, Opcode.CONT):
                continue
            self.frame.extend(ev.data)
            if ev.fin:
                raw, self.frame = bytes(self.frame), bytearray()
                return json.loads(raw.decode("utf-8"))


class _PlainWsSignaller:
    """Plain WebSocket signaller for SSH-forwarded local port 8443 (30 FPS WebRTC without factory QR card!)."""

    def __init__(self, url: str = SSH_WEBRTC_URL):
        self.url = url
        self._ws: Any = None

    async def open(self) -> None:
        import websockets
        self._ws = await websockets.connect(self.url, open_timeout=3.0, close_timeout=1.5)

    async def send(self, payload: dict[str, Any]) -> None:
        await self._ws.send(json.dumps(payload))

    async def message(self) -> dict[str, Any]:
        raw = await self._ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None


class NativeDuckLink:
    """Thread-safe background 30 FPS WebRTC client:
      1. Zero-Pin-Press Native Port 9443 (Noise_NNpsk0_25519_ChaChaPoly_SHA256) when setup code is set
      2. Automatic SSH-forwarded local Port 8443 (ws://127.0.0.1:18443) fallback for 30 FPS H.264 video!
    """

    def __init__(
        self,
        on_state: Optional[Callable[[dict[str, Any]], None]] = None,
        on_tof: Optional[Callable[[dict[str, Any]], None]] = None,
    ):
        self.on_state = on_state
        self.on_tof = on_tof
        self.host: str = ""
        self.robot_id: str = ""
        self.psk: Optional[bytes] = None
        self.setup_code: str = ""

        self.connected: bool = False
        self.mode: str = "offline"  # "native_9443" | "ssh_webrtc" | "offline"
        self.last_error: str = "not configured"
        self.video_info: dict[str, Any] = {}
        self.rotation: int = 0
        self.model_info: dict[str, Any] = {}
        self.tof_beams: list[list[float]] = []

        self._frame_lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._channel: Any = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 1
        self._reconfig_evt: Optional[asyncio.Event] = None

        cfg = load_native_config()
        self.configure(cfg["host"], cfg["setup_code"], persist=False)

    @property
    def configured(self) -> bool:
        return bool(self.host and self.robot_id and self.psk)

    def configure(self, host: str, setup_code: str, persist: bool = True) -> dict[str, Any]:
        host = (host or "").strip()
        code = (setup_code or "").strip()
        if not code:
            self.host = host
            self.setup_code = ""
            self.robot_id = ""
            self.psk = None
            self.last_error = "No setup code configured"
            if persist:
                save_native_config(host, "")
            return {"ok": True, "configured": False}
        parsed = parse_setup_code(code)
        if not parsed:
            return {
                "ok": False,
                "error": "Invalid setup code format (expected md1:<robot-id>:<64-hex-chars> from ChoCho's factory QR card)",
            }
        self.host = host or "microduck.local"
        self.setup_code = code
        self.robot_id, self.psk = parsed
        self.last_error = "connecting..."
        if persist:
            save_native_config(self.host, self.setup_code)
        if self._loop and self._reconfig_evt:
            self._loop.call_soon_threadsafe(self._reconfig_evt.set)
        elif not (self._thread and self._thread.is_alive()):
            self.start()
        return {"ok": True, "configured": True, "robot_id": self.robot_id, "host": self.host}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._loop and self._reconfig_evt:
            self._loop.call_soon_threadsafe(self._reconfig_evt.set)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._reconfig_evt = asyncio.Event()
        try:
            loop.run_until_complete(self._supervisor())
        finally:
            loop.close()

    async def _probe_ssh_webrtc(self) -> bool:
        try:
            r, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", 18443), timeout=0.6)
            w.close()
            try:
                await w.wait_closed()
            except Exception:
                pass
            return True
        except Exception:
            return False

    async def _supervisor(self) -> None:
        while not self._stop.is_set():
            use_noise = self.configured
            if not use_noise:
                if not await self._probe_ssh_webrtc():
                    self.connected = False
                    self.mode = "offline"
                    assert self._reconfig_evt is not None
                    self._reconfig_evt.clear()
                    try:
                        await asyncio.wait_for(self._reconfig_evt.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                    continue
            try:
                await self._connect_once(use_noise=use_noise)
            except Exception as e:
                self.last_error = str(e) or type(e).__name__
                logger.debug("WebRTC link retry (%s): %s", "9443" if use_noise else "18443", self.last_error)
            finally:
                self.connected = False
                self.mode = "offline"
                self._channel = None
                for fut in list(self._pending.values()):
                    if not fut.done():
                        fut.set_exception(ConnectionError("WebRTC channel closed"))
                self._pending.clear()
            if not self._stop.is_set():
                await asyncio.sleep(2.5)

    async def _connect_once(self, use_noise: bool = True) -> None:
        from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        from aiortc.sdp import candidate_from_sdp

        writer = None
        plain_signal: Optional[_PlainWsSignaller] = None
        if use_noise:
            assert self.psk is not None
            reader, writer = await asyncio.wait_for(asyncio.open_connection(self.host, GATEWAY_PORT), timeout=4.5)
            nc = await asyncio.wait_for(_authenticate(reader, writer, self.robot_id, self.psk), timeout=6.0)
            signal: Any = _NoiseSignaller(reader, writer, nc)
            await asyncio.wait_for(signal.open(), timeout=8.0)
        else:
            plain_signal = _PlainWsSignaller(SSH_WEBRTC_URL)
            await asyncio.wait_for(plain_signal.open(), timeout=4.0)
            signal = plain_signal

        try:
            pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
            ready = asyncio.Event()
            ended = asyncio.Event()
            tasks: set[asyncio.Task] = set()

            def spawn(coro: Any) -> asyncio.Task:
                t = asyncio.create_task(coro)
                tasks.add(t)
                t.add_done_callback(lambda _: ended.set())
                return t

            @pc.on("datachannel")
            def on_dc(ch: Any) -> None:
                if ch.label != "control" or self._channel is not None:
                    return
                self._channel = ch
                ch.on("message", self._on_dc_message)
                ch.on("close", ended.set)
                ch.on("open", ready.set)
                if ch.readyState == "open":
                    ready.set()

            @pc.on("track")
            def on_track(track: Any) -> None:
                if track.kind == "video":
                    spawn(self._video_reader(track))

            @pc.on("connectionstatechange")
            def on_pc_state() -> None:
                if pc.connectionState in ("failed", "disconnected", "closed"):
                    ended.set()

            async def negotiate() -> None:
                requested = False
                session_id = None
                early_ice: list[dict[str, Any]] = []

                async def add_ice(ice: dict[str, Any]) -> None:
                    if not ice.get("candidate"):
                        await pc.addIceCandidate(None)
                        return
                    cand = candidate_from_sdp(ice["candidate"].removeprefix("candidate:"))
                    cand.sdpMLineIndex = ice.get("sdpMLineIndex")
                    cand.sdpMid = ice.get("sdpMid")
                    await pc.addIceCandidate(cand)

                while not ended.is_set():
                    msg = await signal.message()
                    kind = msg.get("type")
                    if kind == "welcome":
                        await signal.send({"type": "list"})
                    elif kind == "list" and not requested:
                        prods = msg.get("producers") or []
                        if not prods:
                            raise ConnectionError("No camera producer on duck")
                        requested = True
                        await signal.send({"type": "startSession", "peerId": prods[0]["id"]})
                    elif kind == "sessionStarted" and session_id is None:
                        session_id = msg.get("sessionId")
                    elif kind == "peer" and session_id and msg.get("sessionId") == session_id:
                        if "sdp" in msg:
                            offer = msg["sdp"]
                            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type=offer["type"]))
                            for ice in early_ice:
                                await add_ice(ice)
                            early_ice.clear()
                            await pc.setLocalDescription(await pc.createAnswer())
                            await signal.send({
                                "type": "peer",
                                "sessionId": session_id,
                                "sdp": {"type": "answer", "sdp": pc.localDescription.sdp},
                            })
                        if "ice" in msg:
                            if pc.remoteDescription is None:
                                early_ice.append(msg["ice"])
                            else:
                                await add_ice(msg["ice"])
                    elif kind in ("error", "endSession"):
                        raise ConnectionError(f"Robot ended WebRTC session: {msg}")

            try:
                spawn(negotiate())
                await asyncio.wait_for(ready.wait(), timeout=14.0)
                if ended.is_set():
                    raise ConnectionError("WebRTC ended before control channel opened")

                # Standard MicroDuck API handshake + subscriptions!
                await self._call_async("hello", {"api_version": API_VERSION, "client": "chocho-living-v2"}, 5.0)
                await self._call_async("robot.subscribe", {"hz": 15}, 5.0)
                try:
                    self.video_info = await self._call_async("media.video", {}, 4.0) or {}
                    self.rotation = int(self.video_info.get("rotate", 0)) % 360
                except Exception:
                    pass
                try:
                    self.model_info = await self._call_async("robot.model", {}, 4.0) or {}
                    self.tof_beams = list(self.model_info.get("tof_beams") or [])
                except Exception:
                    pass
                try:
                    await self._call_async("tof.stream", {}, 4.0)
                except Exception as e:
                    logger.debug("Native tof.stream note: %s", e)

                self.connected = True
                self.mode = "native_9443" if use_noise else "ssh_webrtc"
                self.last_error = ""
                if use_noise:
                    logger.info("Native port-9443 WebRTC link CONNECTED to %s (%s) — zero pin press!", self.robot_id, self.host)
                else:
                    logger.info("SSH-forwarded 30 FPS WebRTC link CONNECTED via %s!", SSH_WEBRTC_URL)

                assert self._reconfig_evt is not None
                self._reconfig_evt.clear()
                wait_end = asyncio.create_task(ended.wait())
                wait_rec = asyncio.create_task(self._reconfig_evt.wait())
                done, pending = await asyncio.wait({wait_end, wait_rec}, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
            finally:
                ended.set()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await pc.close()
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
            if plain_signal is not None:
                await plain_signal.close()

    async def _video_reader(self, track: Any) -> None:
        while True:
            frame = await track.recv()
            bgr = frame.to_ndarray(format="bgr24")
            if self.rotation == 90:
                bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif self.rotation == 180:
                bgr = cv2.rotate(bgr, cv2.ROTATE_180)
            elif self.rotation == 270:
                bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            with self._frame_lock:
                self._latest_bgr = bgr
                self._latest_frame_ts = time.monotonic()

    def _on_dc_message(self, raw: Any) -> None:
        try:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            msg = json.loads(text)
        except Exception:
            return
        if "id" in msg and msg["id"] in self._pending:
            fut = self._pending.pop(msg["id"])
            if not fut.done():
                if msg.get("error") is not None:
                    fut.set_exception(RuntimeError(f"RPC error: {msg['error']}"))
                else:
                    fut.set_result(msg.get("result"))
            return
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "robot.state" and self.on_state:
            self.on_state(params)
        elif method == "tof.frame" and self.on_tof:
            self.on_tof(params)

    async def _call_async(self, method: str, params: dict[str, Any], timeout: float = 4.0) -> Any:
        if self._channel is None or self._channel.readyState != "open":
            raise ConnectionError("Native control channel not open")
        cid = self._next_id
        self._next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        payload = json.dumps({"jsonrpc": "2.0", "id": cid, "method": method, "params": params}, separators=(",", ":"))
        self._channel.send(payload)
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(cid, None)

    def call(self, method: str, params: Optional[dict[str, Any]] = None, timeout: float = 4.0) -> Any:
        if not self.connected or not self._loop:
            raise ConnectionError("Native port-9443 link not connected")
        fut = asyncio.run_coroutine_threadsafe(self._call_async(method, params or {}, timeout), self._loop)
        return fut.result(timeout=timeout + 1.0)

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> bool:
        if not self.connected or not self._loop or self._channel is None:
            return False
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}, separators=(",", ":"))

        def _send() -> None:
            try:
                if self._channel is not None and self._channel.readyState == "open":
                    self._channel.send(payload)
            except Exception:
                pass

        self._loop.call_soon_threadsafe(_send)
        return True

    def get_latest_bgr(self, max_age_s: float = 2.0) -> Optional[np.ndarray]:
        with self._frame_lock:
            if self._latest_bgr is None or (time.monotonic() - self._latest_frame_ts) > max_age_s:
                return None
            return self._latest_bgr.copy()

    def grab_frame_jpeg(self, max_dim: int = 640, quality: int = 78) -> bytes:
        bgr = self.get_latest_bgr()
        if bgr is None:
            raise ConnectionError("No fresh WebRTC video frame yet")
        h, w = bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Failed to encode JPEG")
        return buf.tobytes()

    def grab_frame_png(self) -> bytes:
        bgr = self.get_latest_bgr()
        if bgr is None:
            raise ConnectionError("No fresh WebRTC video frame yet")
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode PNG")
        return buf.tobytes()
