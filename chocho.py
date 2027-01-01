"""ChoCho (Pollen Robotics Microduck) Dual-Transport Bridge:
  1. Zero-Pin-Press Native LAN WebRTC + Noise (Port 9443 using factory card `md1:...` code)
  2. SSH-Forwarded Unix Sockets fallback (19001 robotd, 19003 tofd, 19080 camera HTTP)

Also provides:
  - Full 15 Hz `robot.state` tracking (`frames.camera`, `frames.tof`, `safety`, `odom`, `joints`, `targets`)
  - Exact 3D gravity-leveled ToF + camera HUD depth projection (`geometry3d.py`)
  - Timed beak choreography (`ground_pick_with_beak`) + physical beak grip sensing (`BeakGripMonitor`)
  - Click-to-Look (`aim_at_pixel`) + full 0.40 m/s pad walking speed + odometry stall detection
"""

from __future__ import annotations

import collections
import io
import json
import logging
import math
import socket
import threading
import time
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np
from PIL import Image

from geometry3d import (
    BeakGripMonitor,
    is_vec,
    pixel_to_look_target,
    project_tof_hits,
    project_tof_to_camera,
)
from native_link import NativeDuckLink

logger = logging.getLogger("chocho")

EMOTIONS = [
    "angry",
    "curious",
    "defiant",
    "devastated",
    "excited",
    "impatient",
    "laugh",
    "mmh",
    "mock",
    "no",
    "sad",
    "yes",
    "yes_fast",
]

SKILLS = [
    "ground_pick",
    "kick_left",
    "kick_right",
    "sit_toggle",
    "flamingo",
]

SOUNDS = [
    "chirp",
    "greet",
    "inquire",
    "alarm",
    "peck",
    "coo",
    "wheee",
    "bwep",
]

COLORS = ["white", "red", "green", "blue", "yellow", "cyan", "magenta"]


class JsonRpcClient:
    """Thread-safe NDJSON JSON-RPC 2.0 client over TCP (SSH-forwarded Unix socket)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 19001, timeout: float = 3.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self._next_id = 1

    def _ensure_connected(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.settimeout(self.timeout)
        self._sock = s
        self._buf = b""
        return s

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                self._buf = b""

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> bool:
        payload = json.dumps(
            {"jsonrpc": "2.0", "method": method, "params": params or {}},
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        with self._lock:
            for attempt in range(2):
                try:
                    s = self._ensure_connected()
                    s.sendall(payload)
                    return True
                except Exception as e:
                    logger.debug("notify %s failed (attempt %d): %s", method, attempt, e)
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except Exception:
                            pass
                        self._sock = None
            return False

    def call(self, method: str, params: Optional[dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        with self._lock:
            call_id = self._next_id
            self._next_id += 1
            payload = json.dumps(
                {"jsonrpc": "2.0", "id": call_id, "method": method, "params": params or {}},
                separators=(",", ":"),
            ).encode("utf-8") + b"\n"
            for attempt in range(2):
                try:
                    s = self._ensure_connected()
                    s.settimeout(timeout if timeout is not None else self.timeout)
                    s.sendall(payload)
                    deadline = time.monotonic() + (timeout or self.timeout)
                    while True:
                        while b"\n" in self._buf:
                            line, self._buf = self._buf.split(b"\n", 1)
                            if not line.strip():
                                continue
                            msg = json.loads(line.decode("utf-8"))
                            if msg.get("id") == call_id:
                                if "error" in msg and msg["error"] is not None:
                                    raise RuntimeError(f"RPC error ({method}): {msg['error']}")
                                return msg.get("result")
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(f"RPC timeout waiting for {method}")
                        s.settimeout(remaining)
                        chunk = s.recv(65536)
                        if not chunk:
                            raise ConnectionError("socket closed by daemon")
                        self._buf += chunk
                except (ConnectionError, BrokenPipeError, OSError) as e:
                    logger.warning("RPC %s connection error (attempt %d): %s", method, attempt, e)
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except Exception:
                            pass
                        self._sock = None
                        self._buf = b""
                    if attempt == 1:
                        raise


class ToFReader:
    """15 Hz VL53L8CX 8x8 depth reader (accepts BOTH Native Port-9443 frames and SSH tunnel 19003)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 19003,
        get_state: Optional[Callable[[], Optional[dict[str, Any]]]] = None,
        get_beams: Optional[Callable[[], list[list[float]]]] = None,
        get_video: Optional[Callable[[], dict[str, Any]]] = None,
    ):
        self.host = host
        self.port = port
        self._get_state = get_state
        self._get_beams = get_beams
        self._get_video = get_video
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.left_cm: Optional[int] = None
        self.center_cm: Optional[int] = None
        self.right_cm: Optional[int] = None
        self.min_front_cm: Optional[int] = None
        self.corridor_cm: Optional[int] = None
        self.clearer_side: int = 1
        self.last_frame: Optional[dict[str, Any]] = None
        self.last_ts = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def ingest_frame(self, params: dict[str, Any]) -> None:
        d = params.get("distance_mm") or []
        if len(d) != 64:
            return
        self.last_frame = params
        self.last_ts = time.monotonic()

        # Prefer exact gravity-leveled 3D ToF reprojection (drops floor returns even when head tilts down!)
        state = self._get_state() if self._get_state else None
        beams = self._get_beams() if self._get_beams else []
        leveled = project_tof_hits(params, beams, state)
        if leveled and leveled.get("ok"):
            self.left_cm = leveled["left_cm"]
            self.center_cm = leveled["center_cm"]
            self.right_cm = leveled["right_cm"]
            self.corridor_cm = leveled["corridor_cm"]
            self.clearer_side = leveled["clearer_side"]
            present = [x for x in (self.left_cm, self.center_cm, self.right_cm, self.corridor_cm) if x is not None]
            self.min_front_cm = min(present) if present else None
            return

        # Fallback: fixed upper-mid rows 1..4 when full state pose isn't loaded yet
        def zone_cm(cols: range) -> Optional[int]:
            vals = []
            for r in range(1, 5):
                for c in cols:
                    v = d[r * 8 + c]
                    if 40 < v < 3500:
                        vals.append(v)
            if not vals:
                return None
            vals.sort()
            return int(round(vals[len(vals) // 4] / 10.0))

        self.left_cm = zone_cm(range(0, 3))
        self.center_cm = zone_cm(range(3, 5))
        self.right_cm = zone_cm(range(5, 8))
        self.corridor_cm = self.center_cm
        present = [x for x in (self.left_cm, self.center_cm, self.right_cm) if x is not None]
        self.min_front_cm = min(present) if present else None

    def camera_dots(self) -> list[tuple[float, float, int]]:
        """Project current 8x8 ToF distances onto normalized camera coordinates (x_norm, y_norm, cm)."""
        if (time.monotonic() - self.last_ts) > 2.0 or not self.last_frame:
            return []
        state = self._get_state() if self._get_state else None
        beams = self._get_beams() if self._get_beams else []
        video = self._get_video() if self._get_video else {}
        return project_tof_to_camera(self.last_frame, beams, state, video)

    def summary(self) -> dict[str, Any]:
        stale = (time.monotonic() - self.last_ts) > 2.0
        if stale:
            return {"ok": False, "left_cm": None, "center_cm": None, "right_cm": None, "corridor_cm": None}
        return {
            "ok": True,
            "left_cm": self.left_cm,
            "center_cm": self.center_cm,
            "right_cm": self.right_cm,
            "corridor_cm": self.corridor_cm,
            "min_front_cm": self.min_front_cm,
            "clearer_side": self.clearer_side,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            s = None
            try:
                s = socket.create_connection((self.host, self.port), timeout=2.5)
                s.settimeout(3.0)
                s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"tof.stream","params":{}}\n')
                buf = b""
                while not self._stop.is_set():
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        msg = json.loads(line)
                        if msg.get("method") == "tof.frame":
                            self.ingest_frame(msg.get("params") or {})
            except Exception:
                self._stop.wait(1.8)
            finally:
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass


class _DualStreamProxy:
    """Routes fire-and-forget notify() to Native Port-9443 WebRTC when connected, else SSH tunnel."""

    def __init__(self, duck: "ChoCho"):
        self._duck = duck

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> bool:
        return self._duck._notify(method, params)


class ChoCho:
    """High-level controller for ChoCho (Microduck) supporting BOTH Native Port-9443 & SSH Tunnels."""

    def __init__(
        self,
        robot_port: int = 19001,
        tof_port: int = 19003,
        camera_url: str = "http://127.0.0.1:19080/frame",
    ):
        self._ssh_rpc = JsonRpcClient("127.0.0.1", robot_port, timeout=3.5)
        self._ssh_stream_rpc = JsonRpcClient("127.0.0.1", robot_port, timeout=1.0)
        self.stream_rpc = _DualStreamProxy(self)
        self.camera_url = camera_url
        self._http = httpx.Client(timeout=2.5)
        self._http_lock = threading.Lock()
        self._move_stop = threading.Event()
        self._busy_until = 0.0
        self._talk_phase = 0.0

        self.allow_walking = True
        self.last_action = "idle"
        self.last_action_ts = 0.0
        self.head_hold_until = 0.0
        self.on_mute_mic: Optional[Any] = None

        # Live full robot state & kinematics
        self.latest_state: Optional[dict[str, Any]] = None
        self.policy = "unknown"
        self.fallen = False
        self.picked_up = False
        self.yaw = 0.0
        self._yaw_hist: collections.deque[tuple[float, float]] = collections.deque(maxlen=60)
        self.odom_xy: tuple[float, float] = (0.0, 0.0)
        self.trunk_height_m: float = 0.118
        self.video_info: dict[str, Any] = {}
        self.tof_beams: list[list[float]] = []
        self._meta_loaded = False
        self.beak_grip = BeakGripMonitor()

        # ToF reader (gravity-leveled!)
        self.tof = ToFReader(
            "127.0.0.1",
            tof_port,
            get_state=lambda: self.latest_state,
            get_beams=self._get_tof_beams,
            get_video=self._get_video_info,
        )
        self.tof.start()

        # Zero-Pin-Press Native Port-9443 WebRTC Link (starts automatically if DUCK_SETUP_CODE is configured!)
        self.native = NativeDuckLink(
            on_state=self._ingest_state,
            on_tof=self.tof.ingest_frame,
        )
        self.native.start()

        # SSH 15 Hz state watcher (automatically backs off whenever native port-9443 is active)
        self._state_stop = threading.Event()
        self._state_thread = threading.Thread(target=self._watch_ssh_state, args=(robot_port,), daemon=True)
        self._state_thread.start()

    @property
    def transport(self) -> str:
        if self.native.connected:
            return self.native.mode
        if self.latest_state is not None and self.policy != "unknown":
            return "ssh_tunnel"
        return "offline"

    def yaw_at(self, ts: float) -> float:
        """Return ChoCho's closest recorded odometry yaw at monotonic timestamp `ts` (compensates WebRTC video lag!)."""
        hist = list(self._yaw_hist)
        if not hist:
            return self.yaw
        best_yaw = hist[-1][1]
        best_dt = abs(hist[-1][0] - ts)
        for t_s, y in reversed(hist):
            dt = abs(t_s - ts)
            if dt <= best_dt:
                best_dt = dt
                best_yaw = y
            else:
                break
        return best_yaw

    def _get_tof_beams(self) -> list[list[float]]:
        return self.native.tof_beams if self.native.tof_beams else self.tof_beams

    def _get_video_info(self) -> dict[str, Any]:
        return self.native.video_info if self.native.video_info else self.video_info

    def _call(self, method: str, params: Optional[dict[str, Any]] = None, timeout: float = 3.5) -> Any:
        if self.native.connected:
            return self.native.call(method, params, timeout=timeout)
        return self._ssh_rpc.call(method, params, timeout=timeout)

    def _notify(self, method: str, params: Optional[dict[str, Any]] = None) -> bool:
        if self.native.connected:
            return self.native.notify(method, params)
        return self._ssh_stream_rpc.notify(method, params)

    def _ingest_state(self, p: dict[str, Any]) -> None:
        self.latest_state = p
        if "policy" in p:
            self.policy = str(p["policy"])
        odom = p.get("odom") or {}
        if "yaw" in odom:
            self.yaw = float(odom["yaw"])
            self._yaw_hist.append((time.monotonic(), self.yaw))
        pos = odom.get("position")
        if is_vec(pos, 3):
            self.odom_xy = (float(pos[0]), float(pos[1]))
            if float(pos[2]) > 0.03:
                self.trunk_height_m = float(pos[2])
        saf = p.get("safety") or {}
        if "fallen" in saf:
            self.fallen = bool(saf["fallen"])
        if "picked_up" in saf:
            self.picked_up = bool(saf["picked_up"])
        self.beak_grip.update(p)

    def _load_ssh_metadata(self) -> None:
        if self._meta_loaded:
            return
        try:
            m = self._ssh_rpc.call("robot.model", {}, timeout=3.0) or {}
            if m.get("tof_beams"):
                self.tof_beams = list(m["tof_beams"])
            if m.get("trunk_height_m"):
                self.trunk_height_m = float(m["trunk_height_m"])
        except Exception:
            pass
        try:
            v = self._ssh_rpc.call("media.video", {}, timeout=3.0) or {}
            if v:
                self.video_info = v
        except Exception:
            pass
        self._meta_loaded = True

    def _watch_ssh_state(self, robot_port: int) -> None:
        while not self._state_stop.is_set():
            if self.native.connected:
                self._state_stop.wait(1.0)
                continue
            s = None
            try:
                s = socket.create_connection(("127.0.0.1", robot_port), timeout=2.5)
                s.settimeout(3.0)
                s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"robot.subscribe","params":{"hz":15}}\n')
                threading.Thread(target=self._load_ssh_metadata, daemon=True).start()
                buf = b""
                while not self._state_stop.is_set() and not self.native.connected:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        msg = json.loads(line)
                        if msg.get("method") == "robot.state":
                            self._ingest_state(msg.get("params") or {})
            except Exception:
                self._state_stop.wait(1.8)
            finally:
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass

    def ensure_standing(self) -> dict[str, Any]:
        """Reliably stand ChoCho up whether limp, held, seated (policy=='sit'), or fallen."""
        if self.fallen:
            self._mute_mic(3.0)
            self._record("recover_from_fall")
            try:
                self._call("robot.enable", {"on": False, "toggle": False}, timeout=4.0)
                time.sleep(0.35)
                self._call("robot.enable", {"on": True, "toggle": False}, timeout=5.0)
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and self.fallen:
                    time.sleep(0.15)
            except Exception:
                pass
            if self.fallen:
                return {
                    "ok": False,
                    "fallen": True,
                    "policy": self.policy,
                    "reason": "Lying on my side — set me upright on my feet for 1 second!",
                }
        pol = self.policy
        if pol == "walk":
            return {"ok": True, "already_standing": True, "policy": pol}
        self._mute_mic(2.8)
        if pol == "sit":
            self._record("stand_from_sit")
            res = self._call("robot.do", {"skill": "sit_toggle"}, timeout=6.0)
        else:
            self._record("stand_enable")
            res = self._call("robot.enable", {"on": True, "toggle": False}, timeout=6.0)
        deadline = time.monotonic() + 3.2
        while time.monotonic() < deadline and self.policy != "walk":
            time.sleep(0.15)
        if self.policy == "sit":
            res = self._call("robot.do", {"skill": "sit_toggle"}, timeout=6.0)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and self.policy != "walk":
                time.sleep(0.15)
        return {"ok": self.policy == "walk" and not self.fallen, "policy": self.policy, "fallen": self.fallen, "robot": res}

    def ensure_sitting(self) -> dict[str, Any]:
        if self.policy == "sit":
            return {"ok": True, "already_sitting": True, "policy": self.policy}
        self._mute_mic(2.5)
        self._record("sit_down")
        res = self._call("robot.do", {"skill": "sit_toggle"}, timeout=6.0)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and self.policy != "sit":
            time.sleep(0.15)
        return {"ok": self.policy == "sit", "policy": self.policy, "robot": res}

    def _mute_mic(self, seconds: float) -> None:
        if self.on_mute_mic:
            try:
                self.on_mute_mic(seconds)
            except Exception:
                pass

    # ---- Status & Power ----

    def health(self) -> dict[str, Any]:
        return self._call("robot.health", {})

    def mode(self) -> dict[str, Any]:
        return self._call("robot.mode", {})

    def init_pose(self) -> Any:
        self._mute_mic(2.5)
        self._record("init_pose")
        return self._call("robot.init", {}, timeout=8.0)

    def enable(self, on: bool = True) -> Any:
        self._mute_mic(2.2)
        self._record("stand_up" if on else "disable_policy")
        return self._call("robot.enable", {"on": on, "toggle": False}, timeout=6.0)

    def stop(self) -> Any:
        self._move_stop.set()
        self._notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        self.mouth(0.0)
        self._record("stop")
        return self._call("robot.stop", {})

    # ---- Expressions, Sound, LEDs, Skills, Built-in Modes ----

    def do(self, skill: str, wait_s: float = 0.0) -> Any:
        self._mute_mic(max(2.2, wait_s + 0.5))
        self._busy_until = time.monotonic() + max(1.8, wait_s)
        self._record(f"do:{skill}")
        res = self._call("robot.do", {"skill": skill}, timeout=6.0)
        if wait_s > 0:
            time.sleep(wait_s)
        return res

    def ground_pick_with_beak(self) -> dict[str, Any]:
        """Synchronized timed beak grabbing (`0.0s: 1.0 -> 1.4s: 1.0 -> 1.65s: 0.0`) during `ground_pick`,
        followed by physical beak grip verification (`joints[9] - targets[9] > 1.5°`)."""
        if not self.allow_walking:
            return {"ok": False, "reason": "Floor Mode is OFF"}
        if self.policy != "walk" or self.fallen:
            st = self.ensure_standing()
            if not st.get("ok"):
                return st
        self._mute_mic(3.2)
        self._busy_until = time.monotonic() + 3.0
        self._record("ground_pick_with_beak")

        # Open beak wide, launch ground_pick, hold open on the dip, snap shut at bottom (~1.5s)!
        self.mouth(1.0)
        res = self._call("robot.do", {"skill": "ground_pick"}, timeout=6.0)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 2.3:
            el = time.monotonic() - t0
            if el < 1.38:
                val = 1.0
            elif el < 1.65:
                val = max(0.0, 1.0 - (el - 1.38) / 0.27)
            else:
                val = 0.0
            self.mouth(val)
            time.sleep(0.05)

        # Give beak 0.45s to settle closed so BeakGripMonitor measures the exact physical gap
        time.sleep(0.45)
        grip = self.beak_grip.to_dict()
        logger.info("ground_pick_with_beak finished -> grip=%s", grip)
        return {"ok": True, "skill": "ground_pick", "holding": grip["holds"], "grip": grip, "robot": res}

    def sound(self, tag: str) -> Any:
        if tag not in SOUNDS:
            tag = "chirp"
        self._mute_mic(1.2)
        self._record(f"sound:{tag}")
        return self._call("robot.sound", {"tag": tag}, timeout=3.0)

    def flashlight(self, on: bool, color: str = "white", brightness: float = 1.0) -> Any:
        if color not in COLORS:
            color = "white"
        self._record(f"light:{color if on else 'off'}")
        return self._call(
            "robot.flashlight",
            {"on": on, "toggle": False, "color": color, "brightness": float(brightness)},
            timeout=3.0,
        )

    def set_laser_track(self, active: bool) -> Any:
        self._record(f"laser_chase:{active}")
        return self._call("robot.laserTrack", {"active": active}, timeout=3.0)

    def set_soccer(self, active: bool, autonomous: bool = True) -> Any:
        self._record(f"soccer:{active}")
        return self._call("robot.soccer", {"active": active, "autonomous": autonomous}, timeout=3.0)

    def set_theremin(self, active: bool) -> Any:
        self._record(f"theremin:{active}")
        return self._call("robot.theremin", {"active": active}, timeout=3.0)

    def set_native_autonomy(self, active: bool) -> Any:
        self._record(f"native_wander:{active}")
        return self._call("robot.autonomous", {"active": active}, timeout=3.0)

    # ---- Continuous Motion (Head, Gaze, Click-to-Look, Beak, Pose, Walk) ----

    def mouth(self, open_val: float) -> bool:
        val = max(0.0, min(1.0, float(open_val)))
        return self._notify("robot.mouth", {"open": val})

    def lip_sync_step(self, rms: float, speaking: bool) -> None:
        if not speaking or time.monotonic() < self._busy_until or self.beak_grip.holds:
            return
        level = min(1.0, max(0.0, (rms - 0.008) * 5.2))
        self.mouth(level)
        self._talk_phase += 0.35
        if level > 0.12:
            self.head(
                neck_pitch=0.05 * math.sin(self._talk_phase * 0.7),
                head_pitch=-0.06 - 0.08 * level,
                head_yaw=0.10 * math.sin(self._talk_phase * 0.4),
                head_roll=0.08 * math.cos(self._talk_phase * 0.5),
                alpha=0.35,
            )

    def lip_sync_end(self) -> None:
        if time.monotonic() >= self._busy_until and not self.beak_grip.holds:
            self.mouth(0.0)
            self.head(0.0, 0.0, 0.0, 0.0, alpha=0.2)

    def head(
        self,
        neck_pitch: float = 0.0,
        head_pitch: float = 0.0,
        head_yaw: float = 0.0,
        head_roll: float = 0.0,
        alpha: Optional[float] = None,
    ) -> bool:
        params: dict[str, Any] = {
            "neck_pitch": float(neck_pitch),
            "head_pitch": float(head_pitch),
            "head_yaw": float(head_yaw),
            "head_roll": float(head_roll),
        }
        if alpha is not None:
            params["alpha"] = float(alpha)
        return self._notify("robot.head", params)

    def aim_at_pixel(self, x_norm: float, y_norm: float) -> dict[str, Any]:
        """Click-to-Look: point ChoCho's head directly at normalized camera coordinates (0..1, 0..1)!"""
        x_norm = max(0.0, min(1.0, float(x_norm)))
        y_norm = max(0.0, min(1.0, float(y_norm)))
        target = pixel_to_look_target(self.latest_state, self._get_video_info(), x_norm, y_norm)
        if target is None:
            # Fallback to head yaw/pitch offset when camera frame quat isn't ready
            yaw = max(-0.6, min(0.6, (0.5 - x_norm) * 1.1))
            pitch = max(-0.35, min(0.35, (y_norm - 0.5) * 0.8))
            self.head(0.0, pitch, yaw, 0.0, alpha=0.45)
            self.head_hold_until = time.monotonic() + 5.0
            return {"ok": True, "fallback": True, "yaw": round(yaw, 2), "pitch": round(pitch, 2)}
        self._record(f"look_at({x_norm:.2f},{y_norm:.2f})")
        self.head_hold_until = time.monotonic() + 5.0
        res = self._call("robot.look", target, timeout=2.5)
        return {"ok": True, "target": target, "robot": res}

    def look_preset(self, target: str, hold_s: float = 5.0) -> str:
        presets = {
            "up": (0.0, -0.42, 0.0, 0.0),
            "down": (0.28, 0.38, 0.0, 0.0),
            "floor": (0.35, 0.45, 0.0, 0.0),
            "left": (0.0, -0.04, 0.68, 0.10),
            "right": (0.0, -0.04, -0.68, -0.10),
            "center": (0.0, -0.08, 0.0, 0.0),
            "curious": (0.05, -0.12, 0.18, 0.34),
        }
        vals = presets.get(target, presets["center"])
        self._record(f"look:{target}")
        self.head_hold_until = time.monotonic() + max(0.0, float(hold_s))
        for _ in range(7):
            self.head(*vals, alpha=0.40)
            time.sleep(0.04)
        return f"looked {target}"

    def look(self, x: float = 0.8, y: float = 0.0, z: float = 0.1, neck_pitch: float = 0.0) -> Any:
        self._record(f"look({x:.2f},{y:.2f},{z:.2f})")
        return self._call(
            "robot.look",
            {"x": float(x), "y": float(y), "z": float(z), "neck_pitch": float(neck_pitch)},
            timeout=2.0,
        )

    def pose(self, z: float = 0.0, roll: float = 0.0, pitch: float = 0.0, active: bool = True) -> bool:
        params = {"z": float(z), "roll": float(roll), "pitch": float(pitch), "active": bool(active)}
        if not active:
            # Ensure pose-release ALWAYS reaches robotd (stuck active=True silently locks out robot.move!)
            try:
                self._call("robot.pose", params, timeout=1.5)
                return True
            except Exception:
                pass
        return self._notify("robot.pose", params)

    def walk_distance(
        self,
        direction: str = "forward",
        meters: float = 0.6,
        fast: bool = False,
        force: bool = False,
        obstacle_stop_cm: int = 24,
    ) -> dict[str, Any]:
        """Closed-loop odometry distance walk/run with straight-line IMU heading hold & ToF obstacle protection!
        Handles natural living-pet commands like 'run 2 meters ahead', 'go back 1 meter', 'step left'!
        """
        if not self.allow_walking and not force:
            return {"ok": False, "reason": "desk_safe_mode_enabled"}

        if self.policy != "walk" or self.fallen:
            st = self.ensure_standing()
            if not st.get("ok"):
                return {"ok": False, "reason": st.get("reason", f"could_not_stand (policy={self.policy})")}

        direction = direction.lower().strip()
        target_m = max(0.15, min(5.0, float(meters)))

        # Pure sideways strafing barely grips smooth laminate -> always pivot 90° and walk forward briskly!
        if direction in ("left", "right"):
            turn_res = self.turn_degrees(90.0 if direction == "left" else -90.0, force=force)
            if not turn_res.get("ok"):
                return turn_res
            direction = "forward"

        if direction == "forward":
            vx, vy = (0.40 if fast else 0.30), 0.0
        elif direction == "backward":
            vx, vy = (-0.30 if fast else -0.24), 0.0
        elif direction == "left":
            vx, vy = 0.0, (0.28 if fast else 0.22)
        elif direction == "right":
            vx, vy = 0.0, (-0.28 if fast else -0.22)
        else:
            vx, vy = (0.40 if fast else 0.30), 0.0

        # Generous timeout scaled to real walking speed + acceleration ramp
        est_speed = max(0.16, abs(vx) * 0.65 + abs(vy) * 0.45)
        max_dur = max(1.6, min(16.0, target_m / est_speed + 1.5))

        self._move_stop.clear()
        self.pose(0.0, 0.0, 0.0, active=False)
        self._mute_mic(min(max_dur, 1.5))
        self._record(f"{'run' if fast else 'walk'}({direction},{target_m:.2f}m)")

        # Level head forward while running/walking so ToF & camera watch ahead clearly
        self.head(0.0, -0.06, 0.0, 0.0, alpha=0.45)
        self.head_hold_until = time.monotonic() + 1.5

        start_xy = self.odom_xy
        hold_yaw = self.yaw
        t0 = time.monotonic()
        stopped_obstacle = False
        obs_cm: Optional[int] = None
        traveled = 0.0

        while (time.monotonic() - t0) < max_dur and not self._move_stop.is_set() and not self.fallen and not self.picked_up:
            # Refresh short mic mute while actively walking footsteps (still lets loud "Stop!" interrupt!)
            dx = self.odom_xy[0] - start_xy[0]
            dy = self.odom_xy[1] - start_xy[1]
            if direction == "forward":
                traveled = dx * math.cos(hold_yaw) + dy * math.sin(hold_yaw)
            elif direction == "backward":
                traveled = -(dx * math.cos(hold_yaw) + dy * math.sin(hold_yaw))
            else:
                traveled = math.hypot(dx, dy)

            if traveled >= (target_m - 0.04):
                break

            if vx > 0.03:
                c = self.tof.corridor_cm if self.tof.corridor_cm is not None else self.tof.center_cm
                if c is not None and c < obstacle_stop_cm:
                    stopped_obstacle = True
                    obs_cm = c
                    break

            # Gentle closed-loop heading hold so 2-meter runs stay dead-straight!
            yaw_err = math.atan2(math.sin(hold_yaw - self.yaw), math.cos(hold_yaw - self.yaw))
            vyaw = max(-1.1, min(1.1, yaw_err * 2.2)) if abs(yaw_err) > math.radians(4.0) else 0.0

            # Smooth deceleration in final 20cm so ChoCho stops cleanly without stumbling!
            rem = max(0.0, target_m - traveled)
            scale = 0.65 if rem < 0.22 else 1.0
            self._notify("robot.move", {"vx": vx * scale, "vy": vy * scale, "vyaw": vyaw})
            time.sleep(0.045)

        for _ in range(5):
            self._notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
            time.sleep(0.03)

        return {
            "ok": not self.fallen,
            "direction": direction,
            "target_m": round(target_m, 2),
            "traveled_m": round(max(0.0, traveled), 2),
            "fast": fast,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "stopped_obstacle": stopped_obstacle,
            "obstacle_cm": obs_cm,
            "aborted": self._move_stop.is_set(),
        }

    def move_sync(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        duration_s: float = 0.8,
        force: bool = False,
        obstacle_stop_cm: int = 22,
    ) -> dict[str, Any]:
        """Blocking safe walk/turn (up to full 0.40 m/s trained pad speed) with gravity-leveled ToF & stall check."""
        if not self.allow_walking and not force:
            return {"ok": False, "reason": "desk_safe_mode_enabled"}

        if self.policy != "walk" or self.fallen:
            st = self.ensure_standing()
            if not st.get("ok"):
                return {"ok": False, "reason": st.get("reason", f"could_not_stand (policy={self.policy})")}

        # Trained MicroDuck pad limits: +0.40 m/s forward, -0.30 m/s backward, ±0.30 m/s sideways
        duration_s = max(0.20, min(4.5, float(duration_s)))
        vx = max(-0.30, min(0.40, float(vx)))
        vy = max(-0.30, min(0.30, float(vy)))
        vyaw = max(-2.2, min(2.2, float(vyaw)))

        self._move_stop.clear()
        self.pose(0.0, 0.0, 0.0, active=False)
        self._mute_mic(0.55)
        self._record(f"move(vx={vx:.2f},vy={vy:.2f},vyaw={vyaw:.2f},{duration_s:.1f}s)")

        start = time.monotonic()
        end = start + duration_s
        start_xy = self.odom_xy
        start_yaw = self.yaw
        stopped_obstacle = False
        obs_cm = None

        while time.monotonic() < end and not self._move_stop.is_set() and not self.fallen:
            self._mute_mic(0.45)
            if vx > 0.03:
                c = self.tof.corridor_cm if self.tof.corridor_cm is not None else self.tof.center_cm
                if c is not None and c < obstacle_stop_cm:
                    stopped_obstacle = True
                    obs_cm = c
                    break
            self._notify("robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw})
            time.sleep(0.045)

        for _ in range(4):
            self._notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
            time.sleep(0.03)

        actual = round(time.monotonic() - start, 2)
        moved_cm = round(math.hypot(self.odom_xy[0] - start_xy[0], self.odom_xy[1] - start_xy[1]) * 100.0, 1)
        turned_deg = round(math.degrees(math.atan2(math.sin(self.yaw - start_yaw), math.cos(self.yaw - start_yaw))), 1)
        stalled = (actual >= 0.7 and not stopped_obstacle and abs(vx) >= 0.15 and moved_cm < 1.5 and abs(turned_deg) < 5.0)

        return {
            "ok": not stalled,
            "duration_s": actual,
            "moved_cm": moved_cm,
            "turned_deg": turned_deg,
            "stalled": stalled,
            "stopped_by_obstacle": stopped_obstacle,
            "obstacle_cm": obs_cm,
            "tof": self.tof.summary(),
        }

    def turn_degrees(self, delta_deg: float, force: bool = False) -> dict[str, Any]:
        """Closed-loop odometry turn! Positive = LEFT, negative = RIGHT."""
        if not self.allow_walking and not force:
            return {"ok": False, "reason": "desk_safe_mode_enabled"}
        if self.policy != "walk" or self.fallen:
            st = self.ensure_standing()
            if not st.get("ok"):
                return {"ok": False, "reason": st.get("reason", f"could_not_stand (policy={self.policy})")}

        target_deg = max(-180.0, min(180.0, float(delta_deg)))
        if abs(target_deg) < 5.0:
            return {"ok": True, "turned_deg": 0.0}

        vyaw = 2.05 if target_deg > 0 else -1.65
        max_dur = max(0.8, min(3.8, abs(target_deg) / 35.0 + 0.6))

        self._move_stop.clear()
        self.pose(0.0, 0.0, 0.0, active=False)
        self._mute_mic(0.55)
        self._record(f"turn({target_deg:+.0f}deg)")

        start_yaw = self.yaw
        prev_yaw = start_yaw
        accum_rad = 0.0
        target_rad = math.radians(abs(target_deg))
        t0 = time.monotonic()

        while (time.monotonic() - t0) < max_dur and not self._move_stop.is_set() and not self.fallen:
            self._mute_mic(0.45)
            cur = self.yaw
            step = math.atan2(math.sin(cur - prev_yaw), math.cos(cur - prev_yaw))
            prev_yaw = cur
            accum_rad += step if target_deg > 0 else -step
            if accum_rad >= target_rad - math.radians(4.0):
                break
            self._notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": vyaw})
            time.sleep(0.04)

        for _ in range(4):
            self._notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
            time.sleep(0.03)

        turned = math.degrees(accum_rad) * (1.0 if target_deg > 0 else -1.0)
        return {
            "ok": True,
            "requested_deg": round(target_deg, 1),
            "turned_deg": round(turned, 1),
            "duration_s": round(time.monotonic() - t0, 2),
        }

    def move_burst(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        duration_s: float = 0.8,
        force: bool = False,
    ) -> bool:
        threading.Thread(
            target=self.move_sync,
            kwargs={"vx": vx, "vy": vy, "vyaw": vyaw, "duration_s": duration_s, "force": force},
            daemon=True,
        ).start()
        return True

    # ---- Camera (Zero-copy 30 FPS WebRTC OR SSH HTTP /frame) ----

    def grab_frame_bgr(self, max_width: int = 640) -> np.ndarray:
        """Fastest camera frame grab: direct BGR from 30 FPS WebRTC if connected, else SSH HTTP /frame."""
        bgr = self.native.get_latest_bgr() if self.native.connected else None
        if bgr is None:
            png = self.grab_frame_png()
            arr = np.frombuffer(png, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("Failed to decode camera PNG")
        if max_width and bgr.shape[1] > max_width:
            h = int(round(bgr.shape[0] * (max_width / float(bgr.shape[1]))))
            bgr = cv2.resize(bgr, (max_width, h), interpolation=cv2.INTER_AREA)
        return bgr

    def grab_frame_png(self) -> bytes:
        if self.native.connected:
            return self.native.grab_frame_png()
        with self._http_lock:
            r = self._http.get(self.camera_url)
            r.raise_for_status()
            return r.content

    def grab_frame_jpeg(self, max_dim: int = 384, quality: int = 76) -> bytes:
        if self.native.connected:
            return self.native.grab_frame_jpeg(max_dim=max_dim, quality=quality)
        png = self.grab_frame_png()
        img = Image.open(io.BytesIO(png)).convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality)
        return out.getvalue()

    def scan_room_frames(self, max_dim: int = 320) -> list[tuple[str, bytes, dict[str, Any]]]:
        self._mute_mic(2.4)
        self._record("scan_room")
        results = []
        for label, yaw in [("left", 0.58), ("center", 0.0), ("right", -0.58)]:
            for _ in range(5):
                self.head(0.0, -0.10, yaw, 0.0, alpha=0.4)
                time.sleep(0.05)
            time.sleep(0.22)
            jpg = self.grab_frame_jpeg(max_dim=max_dim, quality=72)
            results.append((label, jpg, self.tof.summary()))
        self.head(0.0, -0.08, 0.0, 0.0, alpha=0.35)
        return results

    def _record(self, action: str) -> None:
        self.last_action = action
        self.last_action_ts = time.time()
