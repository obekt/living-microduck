#!/usr/bin/env python3
"""Download all local AI models needed for ChoCho Living Robot v2.

Downloads into ./models/:
  1. Gemma 4 E4B (GGUF Q4_0 + Q8_0 Vision+Audio mmproj)  ~4.9 GB
  2. Kokoro-82M ONNX TTS (int8 ONNX + voice pack)        ~115 MB
  3. YOLOWorld-s open-vocabulary detector (v8s-worldv2)   ~25 MB
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

DOWNLOADS: list[tuple[str, Path]] = [
    (
        "https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_0.gguf",
        MODELS / "gemma4-e4b" / "gemma-4-E4B-it-Q4_0.gguf",
    ),
    (
        "https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/mmproj-gemma-4-E4B-it-Q8_0.gguf",
        MODELS / "gemma4-e4b" / "mmproj-gemma-4-E4B-it-Q8_0.gguf",
    ),
    (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
        MODELS / "kokoro" / "kokoro-v1.0.int8.onnx",
    ),
    (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        MODELS / "kokoro" / "voices-v1.0.bin",
    ),
    (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt",
        MODELS / "vision" / "yolov8s-worldv2.pt",
    ),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"SKIP (already exists): {dest.relative_to(ROOT)}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.relative_to(ROOT)} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "living-microduck/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                sys.stdout.write(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)")
                sys.stdout.flush()
    print()
    shutil.move(tmp, dest)


def main() -> None:
    print(f"Downloading local AI models into {MODELS} ...")
    for url, dest in DOWNLOADS:
        download(url, dest)
    print("\nAll models downloaded! Run ./start.sh to launch ChoCho Living Robot Studio.")


if __name__ == "__main__":
    main()
