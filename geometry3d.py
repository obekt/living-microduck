"""3D Kinematics, Exact Floor-Plane Ray Projection, Gravity-Leveled ToF, Beak Grip & Sightings Memory.

Zero modifications to ChoCho's firmware/filesystem — computes centimeter-accurate 3D geometry
purely from ChoCho's live `robot.state`, `media.video` intrinsics, `robot.model` ToF beams,
and 8x8 VL53L8CX depth frames!
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("geometry3d")

DEFAULT_HFOV_RAD = math.radians(62.0)
DEFAULT_TRUNK_HEIGHT_M = 0.118
BEAK_AHEAD_M = 0.18
CLEARANCE_M = 0.12
TOF_TRUSTED_STATUS = {4, 5, 6, 9, 10, 12, 13}
TOF_NO_TARGET = 255
TOF_FLOOR_SAFETY = 0.85
TOF_CLOSEST_M = 0.08
TOF_TALLEST_M = 0.38
TOF_FARTHEST_M = 1.60
TOF_CONFIRM_M = 0.09

# Beak servo joint index and angular limits (robotd MOUTH_CLOSED / MOUTH_OPEN)
BEAK_JOINT_IDX = 9
BEAK_SHUT_RAD = math.radians(-5.0)
BEAK_WIDE_RAD = math.radians(30.0)
BEAK_SETTLE_S = 0.40
BEAK_HOLD_GAP_RAD = math.radians(1.5)


def is_vec(values: Any, length: int) -> bool:
    return (
        isinstance(values, (list, tuple))
        and len(values) == length
        and all(isinstance(v, (int, float)) and abs(v) < 1e12 and math.isfinite(v) for v in values)
    )


def rotate(q: list[float] | tuple[float, ...], v: list[float] | tuple[float, ...]) -> list[float]:
    """Rotate 3D vector v by unit quaternion q = [w, x, y, z]."""
    w, x, y, z = q
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return [
        v[0] + w * tx + y * tz - z * ty,
        v[1] + w * ty + z * tx - x * tz,
        v[2] + w * tz + x * ty - y * tx,
    ]


def levelling(gravity: list[float] | tuple[float, ...]) -> list[float]:
    """Quaternion taking trunk-frame measured gravity to straight down [0, 0, -1]."""
    if not is_vec(gravity, 3):
        return [1.0, 0.0, 0.0, 0.0]
    n = math.sqrt(sum(g * g for g in gravity))
    if n < 0.5:
        return [1.0, 0.0, 0.0, 0.0]
    g = [v / n for v in gravity]
    axis = [-g[1], g[0], 0.0]
    s = math.hypot(axis[0], axis[1])
    c = -g[2]
    if s < 1e-9:
        return [1.0, 0.0, 0.0, 0.0] if c > 0 else [0.0, 1.0, 0.0, 0.0]
    half = math.atan2(s, c) * 0.5
    return [math.cos(half), axis[0] / s * math.sin(half), axis[1] / s * math.sin(half), 0.0]


def camera_ray(
    video: Optional[dict[str, Any]],
    x_norm: float,
    y_norm: float,
) -> list[float]:
    """Convert normalized image coordinates (0..1 left->right, 0..1 top->bottom) into camera ray [right, down, 1.0]."""
    vid = video or {}
    w = float(vid.get("width") or 1280)
    h = float(vid.get("height") or 720)
    rotation = int(vid.get("rotate", 0)) % 360
    lens = vid.get("intrinsics") or {}
    focal = (w * 0.5) / math.tan(DEFAULT_HFOV_RAD * 0.5)
    fx = float(lens.get("fx") or focal)
    fy = float(lens.get("fy") or focal)
    cx = float(lens.get("cx") or (w * 0.5))
    cy = float(lens.get("cy") or (h * 0.5))

    wide, tall = (h, w) if rotation in (90, 270) else (w, h)
    u = x_norm * wide
    v = y_norm * tall
    if rotation == 90:
        px, py = v, h - u
    elif rotation == 180:
        px, py = w - u, h - v
    elif rotation == 270:
        px, py = w - v, u
    else:
        px, py = u, v

    a = (px - cx) / fx
    b = (py - cy) / fy
    if rotation == 90:
        right, down = -b, a
    elif rotation == 180:
        right, down = -a, -b
    elif rotation == 270:
        right, down = b, -a
    else:
        right, down = a, b
    return [right, down, 1.0]


def camera_unray(
    video: Optional[dict[str, Any]],
    right: float,
    down: float,
) -> tuple[float, float]:
    """Inverse of camera_ray: map camera-frame (right/ahead, down/ahead) -> (x_norm, y_norm) in 0..1."""
    r00 = camera_ray(video, 0.5, 0.5)
    r10 = camera_ray(video, 1.0, 0.5)
    r01 = camera_ray(video, 0.5, 1.0)
    a, b = r00[0], r00[1]
    ax, bx = r10[0] - a, r10[1] - b
    ay, by = r01[0] - a, r01[1] - b
    det = ax * by - ay * bx
    if abs(det) < 1e-12:
        return -1.0, -1.0
    p, q = right - a, down - b
    sx = (p * by - q * ay) / det
    sy = (q * ax - p * bx) / det
    return 0.5 + 0.5 * sx, 0.5 + 0.5 * sy


def project_box_to_floor(
    state: Optional[dict[str, Any]],
    video: Optional[dict[str, Any]],
    x_norm: float,
    bottom_y_norm: float,
    trunk_height_m: Optional[float] = None,
    allow_clipped: bool = False,
) -> Optional[tuple[float, float]]:
    """Intersect bottom-center camera ray with the gravity-leveled floor z=0.

    Returns (ahead_m, left_m) in metres from ChoCho's trunk (+ahead forward, +left to ChoCho's left),
    or None if camera pose is missing, box bottom is clipped off-frame (unless allow_clipped), or ray points up.
    """
    if not state:
        return None
    if not allow_clipped and bottom_y_norm >= 0.985:
        return None

    camera = (state.get("frames") or {}).get("camera") or {}
    pos, quat = camera.get("pos"), camera.get("quat")
    if not is_vec(pos, 3) or not is_vec(quat, 4) or not any(quat):
        return None

    way_trunk = rotate(quat, camera_ray(video, x_norm, min(0.995, bottom_y_norm)))
    gravity = (state.get("safety") or {}).get("gravity") or [0.0, 0.0, -1.0]
    lvl = levelling(gravity)
    eye = rotate(lvl, pos)
    way = rotate(lvl, way_trunk)

    odom_pos = (state.get("odom") or {}).get("position")
    odom_z = float(odom_pos[2]) if is_vec(odom_pos, 3) else 0.0
    height = odom_z if odom_z > 0.03 else (trunk_height_m or DEFAULT_TRUNK_HEIGHT_M)
    if way[2] >= -0.02:
        return None

    reach = -(eye[2] + height) / way[2]
    if reach <= 0.0:
        return None
    ahead = eye[0] + reach * way[0]
    left = eye[1] + reach * way[1]
    if math.hypot(ahead, left) > 6.0:
        return None
    return (round(ahead, 3), round(left, 3))


def pixel_to_look_target(
    state: Optional[dict[str, Any]],
    video: Optional[dict[str, Any]],
    x_norm: float,
    y_norm: float,
    reach_m: float = 1.5,
) -> Optional[dict[str, float]]:
    """Convert a click on ChoCho's camera image (0..1, 0..1) into a trunk-frame robot.look {x, y, z, neck_pitch}."""
    if not state:
        return None
    camera = (state.get("frames") or {}).get("camera") or {}
    pos, quat = camera.get("pos"), camera.get("quat")
    if not is_vec(pos, 3) or not is_vec(quat, 4) or not any(quat):
        return None
    way = rotate(quat, camera_ray(video, x_norm, y_norm))
    mag = math.hypot(*way)
    if mag < 1e-6:
        return None
    scale = reach_m / mag
    head = state.get("head")
    neck_pitch = float(head[0]) if is_vec(head, 4) else 0.0
    return {
        "x": round(pos[0] + scale * way[0], 4),
        "y": round(pos[1] + scale * way[1], 4),
        "z": round(pos[2] + scale * way[2], 4),
        "neck_pitch": neck_pitch,
    }


def default_vl53l8cx_beams() -> list[list[float]]:
    """Synthesize standard 8x8 VL53L8CX 45x45 deg unit beam vectors in sensor frame (+X forward, +Y left, +Z up)
    as fallback if `robot.model` has not been fetched yet."""
    half = math.radians(22.5)
    beams: list[list[float]] = []
    for r in range(8):
        # Row 0 = top (+Z), row 7 = bottom (-Z)
        pitch_frac = (3.5 - r) / 4.0
        tan_z = math.tan(half) * pitch_frac
        for c in range(8):
            # Col 0 = left (+Y), col 7 = right (-Y)
            yaw_frac = (3.5 - c) / 4.0
            tan_y = math.tan(half) * yaw_frac
            mag = math.sqrt(1.0 + tan_y * tan_y + tan_z * tan_z)
            beams.append([1.0 / mag, tan_y / mag, tan_z / mag])
    return beams


DEFAULT_TOF_BEAMS = default_vl53l8cx_beams()


def project_tof_hits(
    tof_frame: Optional[dict[str, Any]],
    tof_beams: Optional[list[list[float]]],
    state: Optional[dict[str, Any]],
    trunk_height_m: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Gravity-leveled 8x8 ToF obstacle detector (strips floor returns dynamically even when head pitches down!).

    Returns dict with:
      - points: list of [x, y, z] obstacle hits in trunk frame
      - confirmed: hits that have a neighbor within 9cm (filters single-pixel noise)
      - corridor_cm: nearest confirmed obstacle directly ahead (within ±12cm width), relative to trunk/beak
      - left_cm, center_cm, right_cm: gravity-leveled nearest non-floor obstacles in left/center/right sectors
      - clearer_side: +1 (left) or -1 (right)
    """
    if not tof_frame or not state:
        return None
    sensor = (state.get("frames") or {}).get("tof") or {}
    pos, quat = sensor.get("pos"), sensor.get("quat")
    ranges = tof_frame.get("distance_mm") or []
    status = tof_frame.get("status") or []
    beams = tof_beams if (tof_beams and len(tof_beams) == len(ranges)) else (
        DEFAULT_TOF_BEAMS if len(ranges) == 64 else None
    )
    if not (is_vec(pos, 3) and is_vec(quat, 4) and beams):
        return None

    gravity = (state.get("safety") or {}).get("gravity") or [0.0, 0.0, -1.0]
    odom_pos = (state.get("odom") or {}).get("position")
    odom_z = float(odom_pos[2]) if is_vec(odom_pos, 3) else 0.0
    height = odom_z if odom_z > 0.03 else (trunk_height_m or DEFAULT_TRUNK_HEIGHT_M)

    lvl = levelling(gravity)
    above = rotate(lvl, pos)[2] + height
    points: list[list[float]] = []

    for i, mm in enumerate(ranges):
        st = status[i] if i < len(status) else 5
        if st == TOF_NO_TARGET or st not in TOF_TRUSTED_STATUS or mm <= 40:
            continue
        r = mm / 1000.0
        way = rotate(quat, beams[i])
        flat = rotate(lvl, way)
        # Drop floor hits dynamically based on actual gravity-leveled height!
        if above > 0.0 and -flat[2] > 0.0 and (r * -flat[2]) >= (above * TOF_FLOOR_SAFETY):
            continue
        if (r * math.hypot(flat[0], flat[1])) < TOF_CLOSEST_M:
            continue
        pt = [pos[k] + r * way[k] for k in range(3)]
        tall = rotate(lvl, pt)[2] + height
        if tall <= TOF_TALLEST_M and math.hypot(pt[0], pt[1]) <= (TOF_FARTHEST_M + BEAK_AHEAD_M):
            points.append(pt)

    confirmed = [
        p for p in points
        if any(q is not p and math.hypot(p[0] - q[0], p[1] - q[1]) <= TOF_CONFIRM_M for q in points)
    ]

    corridor = [p[0] for p in confirmed if p[0] > 0.05 and abs(p[1]) <= CLEARANCE_M]
    left_pts = [math.hypot(p[0], p[1]) for p in confirmed if p[0] > 0.05 and p[1] > 0.07]
    center_pts = [p[0] for p in confirmed if p[0] > 0.05 and abs(p[1]) <= 0.11]
    right_pts = [math.hypot(p[0], p[1]) for p in confirmed if p[0] > 0.05 and p[1] < -0.07]

    left_near = sum(1 for p in confirmed if p[1] > 0 and p[0] < 0.60)
    right_near = sum(1 for p in confirmed if p[1] <= 0 and p[0] < 0.60)

    return {
        "ok": True,
        "points": points,
        "confirmed_count": len(confirmed),
        "corridor_cm": int(round(min(corridor) * 100)) if corridor else None,
        "left_cm": int(round(min(left_pts) * 100)) if left_pts else None,
        "center_cm": int(round(min(center_pts) * 100)) if center_pts else None,
        "right_cm": int(round(min(right_pts) * 100)) if right_pts else None,
        "clearer_side": 1 if left_near <= right_near else -1,
    }


def project_tof_to_camera(
    tof_frame: Optional[dict[str, Any]],
    tof_beams: Optional[list[list[float]]],
    state: Optional[dict[str, Any]],
    video: Optional[dict[str, Any]],
) -> list[tuple[float, float, int]]:
    """Project all valid 8x8 ToF distance readings into normalized camera pixels (x_norm, y_norm, dist_cm)."""
    if not tof_frame or not state:
        return []
    frames = state.get("frames") or {}
    sensor = frames.get("tof") or {}
    camera = frames.get("camera") or {}
    ranges = tof_frame.get("distance_mm") or []
    status = tof_frame.get("status") or []
    beams = tof_beams if (tof_beams and len(tof_beams) == len(ranges)) else (
        DEFAULT_TOF_BEAMS if len(ranges) == 64 else None
    )
    if not (
        beams
        and is_vec(sensor.get("pos"), 3)
        and is_vec(sensor.get("quat"), 4)
        and is_vec(camera.get("pos"), 3)
        and is_vec(camera.get("quat"), 4)
        and any(camera["quat"])
    ):
        return []

    cw, cx, cy, cz = camera["quat"]
    inv_cam = [cw, -cx, -cy, -cz]
    dots: list[tuple[float, float, int]] = []

    for i, mm in enumerate(ranges):
        st = status[i] if i < len(status) else 5
        if st == TOF_NO_TARGET or st not in TOF_TRUSTED_STATUS or not (45 <= mm <= 3000):
            continue
        way = rotate(sensor["quat"], beams[i])
        r = mm / 1000.0
        pt_rel = [sensor["pos"][k] + way[k] * r - camera["pos"][k] for k in range(3)]
        right, down, ahead = rotate(inv_cam, pt_rel)
        if ahead > 0.02:
            ux, uy = camera_unray(video, right / ahead, down / ahead)
            if 0.0 <= ux <= 1.0 and 0.0 <= uy <= 1.0:
                dots.append((round(ux, 4), round(uy, 4), int(round(mm / 10.0))))
    return dots


class BeakGripMonitor:
    """Detects whether ChoCho is physically holding an object between its beak halves
    by monitoring joint #9 (beak) tracking gap `joints[9] - targets[9]` after closing!
    """

    def __init__(self) -> None:
        self._since: Optional[float] = None
        self._empty_gap: Optional[float] = None
        self._last_gap: Optional[float] = None
        self.opening_norm: float = 0.0

    def update(self, state: Optional[dict[str, Any]]) -> None:
        if not state:
            return
        joints = state.get("joints")
        targets = state.get("targets")
        if not is_vec(joints, 15):
            return
        self.opening_norm = max(0.0, min(1.0, (joints[BEAK_JOINT_IDX] - BEAK_SHUT_RAD) / (BEAK_WIDE_RAD - BEAK_SHUT_RAD)))
        if not is_vec(targets, 15) or targets[BEAK_JOINT_IDX] > (BEAK_SHUT_RAD + 0.015):
            self._since = None
            self._last_gap = None
            return
        now = time.monotonic()
        if self._since is None:
            self._since = now
            return
        if (now - self._since) >= BEAK_SETTLE_S:
            gap = float(joints[BEAK_JOINT_IDX] - targets[BEAK_JOINT_IDX])
            self._last_gap = gap
            if self._empty_gap is None or gap < self._empty_gap:
                self._empty_gap = gap

    @property
    def holds(self) -> bool:
        if self._last_gap is None or self._empty_gap is None:
            return False
        return self._last_gap > (self._empty_gap + BEAK_HOLD_GAP_RAD)

    def to_dict(self) -> dict[str, Any]:
        return {
            "opening": round(self.opening_norm, 2),
            "holds": self.holds,
            "gap_deg": None if self._last_gap is None else round(math.degrees(self._last_gap), 1),
        }


class SightingsMemory:
    """Lightweight persistent local memory for object sightings & user notes (survives restarts!)."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path is not None else (Path(__file__).resolve().parent / "memory.json")
        self._lock = threading.Lock()
        self.sightings: dict[str, dict[str, Any]] = {}
        self.notes: list[dict[str, Any]] = []
        self.rules: list[dict[str, Any]] = []
        self._last_save = 0.0
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.sightings = dict(data.get("sightings") or {})
                self.notes = list(data.get("notes") or [])[-50:]
                self.rules = list(data.get("rules") or [])[-20:]
        except Exception as e:
            logger.debug("SightingsMemory load skipped: %s", e)

    def _save(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_save) < 8.0:
            return
        self._last_save = now
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "sightings": self.sightings,
                        "notes": self.notes[-50:],
                        "rules": self.rules[-20:],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except Exception as e:
            logger.debug("SightingsMemory save skipped: %s", e)

    def record_sighting(
        self,
        label: str,
        ahead_m: Optional[float],
        left_m: Optional[float],
        conf: float,
    ) -> None:
        key = label.lower().strip()
        if not key or conf < 0.38:
            return
        now = time.time()
        with self._lock:
            prev = self.sightings.get(key)
            count = int(prev.get("count", 0)) + 1 if prev else 1
            self.sightings[key] = {
                "label": key,
                "ahead_m": ahead_m,
                "left_m": left_m,
                "conf": round(conf, 2),
                "last_ts": now,
                "count": count,
            }
            self._save(force=False)

    def add_note(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        with self._lock:
            self.notes.append({"text": clean, "ts": time.time()})
            if len(self.notes) > 50:
                self.notes = self.notes[-50:]
            self._save(force=True)

    def add_rule(self, target: str, reaction: str, once: bool = False) -> dict[str, Any]:
        tgt = target.lower().strip()
        rxn = reaction.lower().strip()
        if not tgt or not rxn:
            return {}
        rule = {"target": tgt, "reaction": rxn, "once": bool(once), "ts": time.time()}
        with self._lock:
            self.rules = [r for r in self.rules if r.get("target") != tgt]
            self.rules.append(rule)
            if len(self.rules) > 20:
                self.rules = self.rules[-20:]
            self._save(force=True)
        return rule

    def remove_rule(self, target: Optional[str] = None) -> int:
        with self._lock:
            before = len(self.rules)
            if not target or target.lower().strip() in ("all", "*"):
                self.rules.clear()
            else:
                key = target.lower().strip()
                self.rules = [r for r in self.rules if key not in str(r.get("target", "")).lower()]
            removed = before - len(self.rules)
            if removed:
                self._save(force=True)
            return removed

    def list_rules(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.rules]

    def clear(self) -> None:
        with self._lock:
            self.sightings.clear()
            self.notes.clear()
            self.rules.clear()
            self._save(force=True)

    def prompt_summary(self, max_age_s: float = 900.0) -> str:
        now = time.time()
        parts: list[str] = []
        with self._lock:
            recent = [
                v for v in self.sightings.values()
                if (now - float(v.get("last_ts", 0))) <= max_age_s
            ]
            recent.sort(key=lambda x: x["last_ts"], reverse=True)
            for s in recent[:6]:
                age = int(now - s["last_ts"])
                age_s = f"{age}s ago" if age < 90 else f"{age // 60}m ago"
                if s.get("ahead_m") is not None:
                    side = f"{abs(s['left_m'])*100:.0f}cm {'left' if s['left_m'] >= 0 else 'right'}"
                    parts.append(f"{s['label']} ({s['ahead_m']*100:.0f}cm ahead, {side}, {age_s})")
                else:
                    parts.append(f"{s['label']} ({age_s})")
            notes = [n["text"] for n in self.notes[-6:]]
            rules = [
                f"IF see '{r['target']}' -> {r['reaction']}" + (" (once)" if r.get("once") else "")
                for r in self.rules[-8:]
            ]

        out = []
        if rules:
            out.append("Active taught rules: " + "; ".join(rules))
        if notes:
            out.append("Saved notes: " + " | ".join(notes))
        if parts:
            out.append("Recent sightings: " + "; ".join(parts))
        return " | ".join(out)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sightings": dict(self.sightings),
                "notes": list(self.notes[-15:]),
                "rules": [dict(r) for r in self.rules],
            }
