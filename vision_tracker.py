"""Real-time Open-Vocabulary Vision Tracker (~58 FPS on Apple Silicon MPS) using YOLOWorld-s.

Detects people, phones, cans, bottles, balls, shoes, or ANY arbitrary object named by voice,
and renders a sleek live AI HUD overlay for ChoCho's POV stream.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLOWorld

logger = logging.getLogger("vision_tracker")

MODEL_PATH = str(Path(__file__).resolve().parent / "models" / "vision" / "yolov8s-worldv2.pt")

DEFAULT_CLASSES = [
    "person",
    "cell phone",
    "drink box",
    "juice box",
    "milk carton",
    "beer can",
    "soda can",
    "bottle",
    "cup",
    "ball",
    "shoe",
    "toy",
    "dog",
    "cat",
]

# Expand colloquial voice target names into clean open-vocab detection aliases
TARGET_SYNONYMS: dict[str, list[str]] = {
    "cardboard box": ["drink box", "juice box", "milk carton", "small box", "carton", "package", "beer can", "cardboard box"],
    "box": ["drink box", "juice box", "milk carton", "small box", "carton", "package", "beer can", "soda can"],
    "small box": ["drink box", "juice box", "milk carton", "small box", "carton", "package", "beer can", "soda can"],
    "carton": ["drink box", "juice box", "milk carton", "carton", "beer can", "soda can"],
    "drink": ["drink box", "juice box", "milk carton", "beer can", "soda can", "bottle"],
    "juice": ["juice box", "drink box", "milk carton", "beer can", "soda can"],
    "drink box": ["drink box", "juice box", "milk carton", "carton", "beer can", "soda can"],
    "juice box": ["juice box", "drink box", "milk carton", "carton", "beer can", "soda can"],
    "package": ["drink box", "juice box", "small box", "carton", "package", "beer can"],
    "beer can": ["beer can", "soda can", "aluminum can", "drink can", "drink box"],
    "can": ["beer can", "soda can", "aluminum can", "drink can", "drink box"],
    "beer": ["beer can", "beer bottle", "drink can", "bottle"],
    "person": ["person"],
    "human": ["person"],
    "me": ["person"],
    "owner": ["person"],
    "phone": ["cell phone", "smartphone", "phone"],
    "ball": ["ball", "soccer ball", "tennis ball", "sports ball"],
    "shoe": ["shoe", "sneaker", "slipper", "boot"],
    "bottle": ["bottle", "water bottle", "beer bottle"],
    "this": ["drink box", "juice box", "milk carton", "beer can", "soda can", "bottle", "cup", "ball", "shoe", "toy", "small box"],
    "thing": ["drink box", "juice box", "milk carton", "beer can", "soda can", "bottle", "cup", "ball", "shoe", "toy", "small box"],
    "object": ["drink box", "juice box", "milk carton", "beer can", "soda can", "bottle", "cup", "ball", "shoe", "toy", "small box"],
}


@dataclass
class Detection:
    label: str
    conf: float
    x_norm: float        # 0.0 (left) .. 1.0 (right)
    y_norm: float        # 0.0 (top)  .. 1.0 (bottom)
    w_norm: float        # width fraction
    h_norm: float        # height fraction
    bottom_y_norm: float # bottom edge 0.0..1.0 (1.0 = bottom edge near feet)
    xyxy: tuple[int, int, int, int]
    ahead_m: Optional[float] = None  # Exact 3D floor-plane distance ahead of trunk (m)
    left_m: Optional[float] = None   # Exact 3D lateral offset (+left, -right) from trunk (m)


def expand_target_aliases(target: str) -> list[str]:
    import re
    t = re.sub(r"\(.*?\)", "", target).lower().strip()
    if t in TARGET_SYNONYMS:
        return list(TARGET_SYNONYMS[t])
    for key, vals in TARGET_SYNONYMS.items():
        if key in t:
            return [t] + [v for v in vals if v != t]
    return [t] if t else ["object"]


class VisionTracker:
    """Thread-safe 58 FPS open-vocabulary detector on Apple Silicon MPS."""

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._lock = threading.Lock()
        self._model: Optional[YOLOWorld] = None
        self._active_classes: list[str] = list(DEFAULT_CLASSES)
        self.latest_detections: list[Detection] = []
        self.latest_fps: float = 0.0
        self.locked_target: Optional[str] = None
        self.hud_enabled: bool = True
        self.show_tof_dots: bool = True

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            t0 = time.monotonic()
            logger.info("Loading YOLOWorld-s open-vocab tracker on %s...", self.device)
            m = YOLOWorld(self.model_path)
            m.set_classes(self._active_classes)
            # Warm up MPS kernel on a tiny dummy image
            dummy = np.zeros((360, 640, 3), dtype=np.uint8)
            m.predict(dummy, device=self.device, imgsz=640, conf=0.25, verbose=False)
            self._model = m
            logger.info("YOLOWorld-s ready in %.0fms on %s", (time.monotonic() - t0) * 1000, self.device)

    def ensure_classes(self, extra_classes: list[str]) -> None:
        """Dynamically register new open-vocabulary target classes if not already loaded."""
        want = [c.lower().strip() for c in extra_classes if c.strip()]
        with self._lock:
            if self._model is None:
                # Will load with merged classes
                for c in want:
                    if c not in self._active_classes:
                        self._active_classes.append(c)
                return
            missing = [c for c in want if c not in self._active_classes]
            if not missing:
                return
            # Cap total vocabulary to 24 classes to keep CLIP text embeddings crisp & fast
            merged = list(DEFAULT_CLASSES)
            for c in want:
                if c not in merged:
                    merged.append(c)
            merged = merged[:24]
            self._active_classes = merged
            self._model.set_classes(self._active_classes)
            logger.info("Updated YOLOWorld classes: %s", self._active_classes)

    def detect_bgr(self, img_bgr: np.ndarray, conf: float = 0.24, imgsz: int = 640) -> list[Detection]:
        if self._model is None:
            self.load()
        h, w = img_bgr.shape[:2]
        t0 = time.monotonic()
        with self._lock:
            res = self._model.predict(
                img_bgr, device=self.device, imgsz=imgsz, conf=conf, verbose=False
            )[0]
        dt = max(1e-4, time.monotonic() - t0)
        self.latest_fps = round(1.0 / dt, 1)

        dets: list[Detection] = []
        if res.boxes is not None:
            for b in res.boxes:
                cls_id = int(b.cls[0])
                label = str(res.names[cls_id]).lower()
                score = float(b.conf[0])
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                cx = ((x1 + x2) * 0.5) / w
                cy = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                by = y2 / h
                dets.append(
                    Detection(
                        label=label,
                        conf=score,
                        x_norm=max(0.0, min(1.0, cx)),
                        y_norm=max(0.0, min(1.0, cy)),
                        w_norm=max(0.0, min(1.0, bw)),
                        h_norm=max(0.0, min(1.0, bh)),
                        bottom_y_norm=max(0.0, min(1.0, by)),
                        xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    )
                )
        dets.sort(key=lambda d: d.conf, reverse=True)
        self.latest_detections = dets
        return dets

    def detect_bytes(self, img_bytes: bytes, conf: float = 0.24, imgsz: int = 640) -> tuple[np.ndarray, list[Detection]]:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Failed to decode camera frame")
        return img_bgr, self.detect_bgr(img_bgr, conf=conf, imgsz=imgsz)

    def find_best(self, img_bgr: np.ndarray, target: str, conf: float = 0.18) -> Optional[Detection]:
        aliases = expand_target_aliases(target)
        self.ensure_classes(aliases)
        dets = self.detect_bgr(img_bgr, conf=conf, imgsz=640)
        matches = [d for d in dets if d.label in aliases]
        if not matches:
            return None
        # Prefer exact target name if present, else highest confidence * slight size bonus
        exact = [d for d in matches if d.label == aliases[0]]
        pool = exact if exact else matches
        pool.sort(key=lambda d: d.conf + 0.15 * d.h_norm, reverse=True)
        return pool[0]

    def summary_text(self) -> str:
        dets = self.latest_detections
        if not dets:
            return "none"
        parts = []
        for d in dets[:5]:
            if d.ahead_m is not None:
                dist = f"{int(round(d.ahead_m*100))}cm"
            else:
                dist = f"h={int(d.h_norm*100)}%"
            pos = "left" if d.x_norm < 0.36 else ("right" if d.x_norm > 0.64 else "center")
            parts.append(f"{d.label}({pos}, {dist}, {int(d.conf*100)}%)")
        return ", ".join(parts)

    def annotate_bgr(
        self,
        img_bgr: np.ndarray,
        dets: Optional[list[Detection]] = None,
        tof_dots: Optional[list[tuple[float, float, int]]] = None,
    ) -> np.ndarray:
        """Draw crisp viral-ready AI Vision HUD bounding boxes + exact 3D cm distances + ToF depth dots."""
        if not self.hud_enabled:
            return img_bgr
        out = img_bgr.copy()
        h, w = out.shape[:2]
        use_dets = self.latest_detections if dets is None else dets
        target_aliases = expand_target_aliases(self.locked_target) if self.locked_target else []

        # Optional projected 64-zone ToF depth dots overlaid directly on the camera view!
        if self.show_tof_dots and tof_dots:
            for ux, uy, cm in tof_dots:
                px, py = int(ux * w), int(uy * h)
                if cm <= 25:
                    dot_col = (70, 90, 255)      # red (very close)
                elif cm <= 65:
                    dot_col = (50, 220, 255)     # yellow-cyan (mid)
                else:
                    dot_col = (190, 230, 120)    # soft green (open)
                cv2.circle(out, (px, py), 3, dot_col, -1, cv2.LINE_AA)
                if cm <= 95:
                    cv2.putText(out, f"{cm}", (px + 4, py + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, dot_col, 1, cv2.LINE_AA)

        # Subtle center crosshair
        cx, cy = w // 2, h // 2
        cv2.line(out, (cx - 12, cy), (cx + 12, cy), (90, 210, 255), 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy - 12), (cx, cy + 12), (90, 210, 255), 1, cv2.LINE_AA)

        for d in use_dets[:8]:
            # Resolution-independent box coordinates so preview size can differ from detection frame
            x1 = max(0, int((d.x_norm - d.w_norm * 0.5) * w))
            y1 = max(0, int((d.y_norm - d.h_norm * 0.5) * h))
            x2 = min(w - 1, int((d.x_norm + d.w_norm * 0.5) * w))
            y2 = min(h - 1, int((d.y_norm + d.h_norm * 0.5) * h))
            is_target = d.label in target_aliases
            color = (50, 235, 130) if is_target else ((70, 90, 255) if d.label == "cell phone" else (255, 200, 60))
            thickness = 3 if is_target else 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            dist_tag = f" {int(round(d.ahead_m*100))}cm" if d.ahead_m is not None else ""
            tag = f"{'LOCK ' if is_target else ''}{d.label.upper()}{dist_tag} {int(d.conf*100)}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ty = max(th + 8, y1 - 6)
            cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), color, -1)
            cv2.putText(out, tag, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (12, 14, 20), 2, cv2.LINE_AA)

        return out
