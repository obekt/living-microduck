"""ChoCho Living Robot v2 Audio — 24-bit facemic + Silero Neural VAD + Kokoro Onboard Speaker.

Key v2 upgrades:
  - Neural Silero VAD ONNX (512-sample / 32ms frames) replaces naive energy threshold ->
    zero false triggers on footsteps, clanks, or room hum!
  - Sends clean 16 kHz WAV clips DIRECTLY to Gemma 4 E4B's native audio encoder (no Whisper
    gibberish like 'Parkland Parkland' or 'Altyazı M.' — hears true tone & emotion!)
  - Crash-proof SSH ControlMaster auto-reconnect (never dies if ChoCho reboots or charges)
  - Supports non-blocking Talk-While-Moving via Kokoro-82M -> ChoCho's onboard speaker!
"""

from __future__ import annotations

import collections
import io
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from dotenv import dotenv_values
from kokoro_onnx import Kokoro
from silero_vad import load_silero_vad

logger = logging.getLogger("chocho_audio")

ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"
CTRL_SOCK = "/tmp/chocho-ctrl.sock"
KOKORO_MODEL = str(ROOT_DIR / "models" / "kokoro" / "kokoro-v1.0.int8.onnx")
KOKORO_VOICES = str(ROOT_DIR / "models" / "kokoro" / "voices-v1.0.bin")

VOICE_OPTIONS = [
    ("am_puck", "Puck (playful cheeky)"),
    ("af_heart", "Heart (expressive warm)"),
    ("af_bella", "Bella (bright energetic)"),
    ("am_adam", "Adam (bold narrator)"),
    ("bm_george", "George (posh British critic)"),
    ("bf_emma", "Emma (sharp British)"),
]


def _ssh_config() -> tuple[str, str, str]:
    """Read (ssh_user, duck_ip, ssh_password) dynamically from environment or local .env."""
    vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    host = (os.environ.get("DUCK_HOST") or vals.get("DUCK_HOST") or "").strip()
    user = (os.environ.get("DUCK_SSH_USER") or vals.get("DUCK_SSH_USER") or "microduck").strip()
    pw = (os.environ.get("DUCK_SSH_PASSWORD") or vals.get("DUCK_SSH_PASSWORD") or "microduck").strip()
    return user, host, pw


def _ssh_target() -> str:
    user, host, _ = _ssh_config()
    return f"{user}@{host}" if host else ""


def ensure_ssh_master(duck_ip: Optional[str] = None, password: Optional[str] = None) -> bool:
    """Crash-proof check/creation of the multiplexed SSH ControlMaster socket."""
    user, cfg_ip, cfg_pw = _ssh_config()
    ip = (duck_ip or cfg_ip).strip()
    pw = password if password is not None else cfg_pw
    if not ip:
        return False
    target = f"{user}@{ip}"
    try:
        check = subprocess.run(
            ["ssh", "-S", CTRL_SOCK, "-O", "check", target],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if check.returncode == 0:
            return True
    except Exception:
        pass

    try:
        if os.path.exists(CTRL_SOCK):
            os.remove(CTRL_SOCK)
    except OSError:
        pass

    try:
        res = subprocess.run(
            [
                "sshpass",
                "-p",
                pw,
                "ssh",
                "-M",
                "-S",
                CTRL_SOCK,
                "-fN",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=4",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                target,
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if res.returncode != 0:
            logger.debug("SSH ControlMaster failed: %s", res.stderr.strip())
            return False
        return True
    except Exception as e:
        logger.debug("SSH ControlMaster timeout/error: %s", e)
        return False


def pcm_to_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    """Normalize quiet 24-bit facemic speech cleanly and encode as 16 kHz PCM_16 WAV bytes."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1e-6:
        gain = min(0.85 / peak, 160.0)
        norm = np.clip(samples * gain, -1.0, 1.0).astype(np.float32)
    else:
        norm = samples.astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, norm, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class ChoChoSpeaker:
    """Synthesizes speech with Kokoro-82M and plays it out of ChoCho's onboard speaker with lip-sync."""

    def __init__(
        self,
        on_lip_sync: Optional[Callable[[float, bool], None]] = None,
        on_speech_done: Optional[Callable[[], None]] = None,
        on_mute_mic: Optional[Callable[[float], None]] = None,
    ):
        self.on_lip_sync = on_lip_sync
        self.on_speech_done = on_speech_done
        self.on_mute_mic = on_mute_mic
        self._kokoro: Optional[Kokoro] = None
        self._lock = threading.Lock()
        self.voice = "am_puck"
        self.speed = 1.15
        self.output_target = "duck"  # "duck" | "both" | "mac" | "quacks_only"
        self.is_speaking = False

    def _get_kokoro(self) -> Kokoro:
        if self._kokoro is None:
            logger.info("Loading Kokoro-82M ONNX TTS...")
            self._kokoro = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
        return self._kokoro

    def warmup(self) -> None:
        try:
            k = self._get_kokoro()
            k.create("hi", voice=self.voice, speed=self.speed, lang="en-us")
        except Exception as e:
            logger.warning("Kokoro warmup error: %s", e)

    def speak_async(self, text: str) -> threading.Thread:
        """Start speaking in background thread (enables Talk-While-Moving!)."""
        t = threading.Thread(target=self.speak, args=(text,), daemon=True)
        t.start()
        return t

    def speak(self, text: str) -> float:
        """Synthesize and play text aloud. Returns audio duration in seconds."""
        clean = text.strip()
        if not clean or self.output_target == "quacks_only":
            return 0.0

        with self._lock:
            # Pre-mute briefly BEFORE synthesis so the ~400ms Kokoro delay cannot trigger self-interrupts!
            if self.on_mute_mic:
                self.on_mute_mic(1.0)
            t0 = time.monotonic()
            k = self._get_kokoro()
            samples, sr = k.create(clean, voice=self.voice, speed=self.speed, lang="en-us")
            samples = np.asarray(samples, dtype=np.float32)
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            if peak > 0:
                gain = min(0.92 / peak, 2.2)
                samples = np.clip(samples * gain, -0.98, 0.98)

            dur_s = len(samples) / float(sr)
            logger.info("TTS %.2fs in %.0fms (%s): %r", dur_s, (time.monotonic() - t0) * 1000, self.voice, clean)

            if self.on_mute_mic:
                self.on_mute_mic(dur_s + 0.40)

            self.is_speaking = True
            pcm16 = (samples * 32767.0).astype("<i2").tobytes()

            duck_proc: Optional[subprocess.Popen] = None
            target = _ssh_target()
            if self.output_target in ("duck", "both") and target:
                if ensure_ssh_master():
                    duck_proc = subprocess.Popen(
                        [
                            "ssh",
                            "-S",
                            CTRL_SOCK,
                            target,
                            f"aplay -q -D default -t raw -f S16_LE -r {sr} -c 1",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    assert duck_proc.stdin is not None

                    def _feed(p=duck_proc, data=pcm16):
                        try:
                            p.stdin.write(data)
                            p.stdin.close()
                        except Exception:
                            pass

                    threading.Thread(target=_feed, daemon=True).start()

            if self.output_target in ("mac", "both"):
                try:
                    sd.play(samples, sr, blocking=False)
                except Exception as e:
                    logger.debug("Mac speaker play failed: %s", e)

            step_samples = max(1, int(sr / 25))
            start_t = time.monotonic()
            if self.output_target in ("duck", "both"):
                time.sleep(0.10)
            for idx in range(0, len(samples), step_samples):
                chunk = samples[idx : idx + step_samples]
                rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                if self.on_lip_sync:
                    self.on_lip_sync(rms, True)
                target_t = start_t + 0.10 + (idx + step_samples) / float(sr)
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)

            if duck_proc is not None:
                try:
                    duck_proc.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    duck_proc.kill()

            self.is_speaking = False
            if self.on_speech_done:
                self.on_speech_done()
            if self.on_mute_mic:
                self.on_mute_mic(0.60)
            return dur_s

    def play_pcm_f32(self, samples: np.ndarray, sr: int = 24000) -> float:
        """Play raw mono float32 PCM (e.g. MiniCPM-o 5.5 native 24 kHz TTS) with beak lip-sync."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0 or self.output_target == "quacks_only":
            return 0.0

        with self._lock:
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > 1e-4:
                gain = min(0.92 / peak, 3.0)
                arr = np.clip(arr * gain, -0.98, 0.98)

            dur_s = len(arr) / float(sr)
            if self.on_mute_mic:
                self.on_mute_mic(dur_s + 0.18)

            self.is_speaking = True
            pcm16 = (arr * 32767.0).astype("<i2").tobytes()

            duck_proc: Optional[subprocess.Popen] = None
            target = _ssh_target()
            if self.output_target in ("duck", "both") and target:
                if ensure_ssh_master():
                    duck_proc = subprocess.Popen(
                        [
                            "ssh",
                            "-S",
                            CTRL_SOCK,
                            target,
                            f"aplay -q -D default -t raw -f S16_LE -r {int(sr)} -c 1",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    assert duck_proc.stdin is not None

                    def _feed(p=duck_proc, data=pcm16):
                        try:
                            p.stdin.write(data)
                            p.stdin.close()
                        except Exception:
                            pass

                    threading.Thread(target=_feed, daemon=True).start()

            if self.output_target in ("mac", "both"):
                try:
                    sd.play(arr, int(sr), blocking=False)
                except Exception as e:
                    logger.debug("Mac speaker play_pcm_f32 failed: %s", e)

            step_samples = max(1, int(sr / 25))
            start_t = time.monotonic()
            lead = 0.08 if self.output_target in ("duck", "both") else 0.0
            if lead:
                time.sleep(lead)
            for idx in range(0, len(arr), step_samples):
                chunk = arr[idx : idx + step_samples]
                rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                if self.on_lip_sync:
                    self.on_lip_sync(rms, True)
                target_t = start_t + lead + (idx + step_samples) / float(sr)
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)

            if duck_proc is not None:
                try:
                    duck_proc.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    duck_proc.kill()

            self.is_speaking = False
            if self.on_speech_done:
                self.on_speech_done()
            if self.on_mute_mic:
                self.on_mute_mic(0.22)
            return dur_s


class ChoChoMicListener:
    """Streams ChoCho's 24-bit head mic -> Silero Neural VAD (Gemma 4) and/or raw 16kHz PCM stream (MiniCPM-o)."""

    def __init__(
        self,
        on_speech_wav: Callable[[bytes, float, float], None],
        on_state: Optional[Callable[[str], None]] = None,
        on_raw_audio: Optional[Callable[[np.ndarray, float, float, bool], None]] = None,
    ):
        self.on_speech_wav = on_speech_wav
        self.on_state = on_state
        # Continuous 32 ms (512-sample @ 16 kHz) boosted float32 PCM hook for full-duplex streaming:
        # args = (boosted_f32_512, raw_rms, vad_prob, is_muted)
        self.on_raw_audio = on_raw_audio
        # When True, raw 16 kHz audio still streams to `on_raw_audio`, while VAD clip dispatch is paused
        self.duplex_passthrough = False
        self.sample_rate = 16000
        # Silero VAD requires exact 512-sample chunks at 16 kHz (= 32 ms)
        self.frame_samples = 512

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._muted_until = 0.0
        self._vad = None

        self.running = False
        self.vad_state = "stopped"  # stopped | listening | hearing | muted | reconnecting
        self.live_rms = 0.0
        self.live_vad_prob = 0.0
        self.noise_floor = 0.00020
        self.sensitivity = 1.0  # scales pre-amp gain for Silero VAD (0.4..2.5)
        self.vad_threshold = 0.45

    def mute_for(self, seconds: float) -> None:
        self._muted_until = max(self._muted_until, time.monotonic() + seconds)

    def _set_state(self, st: str) -> None:
        if self.vad_state != st:
            self.vad_state = st
            if self.on_state:
                try:
                    self.on_state(st)
                except Exception:
                    pass

    def load_vad(self) -> None:
        if self._vad is None:
            t0 = time.monotonic()
            self._vad = load_silero_vad(onnx=True)
            logger.info("Silero VAD ONNX loaded in %.0fms", (time.monotonic() - t0) * 1000)

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.running = False
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._proc = None
        self.live_vad_prob = 0.0
        self._set_state("stopped")

    def _run(self) -> None:
        self.load_vad()
        frame_bytes = self.frame_samples * 4  # S32_LE (24-bit PDM)

        while not self._stop.is_set():
            target = _ssh_target()
            if not target or not ensure_ssh_master():
                self._set_state("reconnecting")
                self._stop.wait(2.5)
                continue

            logger.info("Opening ChoCho facemic stream (24-bit S32_LE @ 16kHz -> Silero VAD)...")
            try:
                self._proc = subprocess.Popen(
                    [
                        "ssh",
                        "-S",
                        CTRL_SOCK,
                        target,
                        "arecord -q -D plughw:1,0 -t raw -f S32_LE -r 16000 -c 1",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                logger.warning("Failed to spawn facemic SSH: %s", e)
                self._set_state("reconnecting")
                self._stop.wait(2.5)
                continue

            assert self._proc.stdout is not None
            self._vad.reset_states()
            self._set_state("listening")

            pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=10)  # ~320ms pre-roll
            speech_frames: list[np.ndarray] = []
            in_speech = False
            speech_hit_frames = 0
            silence_frames = 0
            max_speech_frames = int(7.5 / 0.032)   # 7.5s max utterance
            end_silence_frames = int(0.48 / 0.032) # ~480ms snappy pause -> 200ms faster response!

            try:
                while not self._stop.is_set():
                    raw = self._proc.stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        logger.warning("facemic stream closed; will reconnect cleanly...")
                        break

                    samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
                    samples = samples - float(np.mean(samples))
                    rms = float(np.sqrt(np.mean(samples * samples)))
                    self.live_rms = rms

                    now = time.monotonic()
                    if now < self._muted_until:
                        in_speech = False
                        speech_frames.clear()
                        speech_hit_frames = 0
                        silence_frames = 0
                        pre_roll.clear()
                        self.live_vad_prob = 0.0
                        self._set_state("muted")
                        if self.on_raw_audio:
                            try:
                                # Pass boosted samples + muted=True so duplex can zero echo OR detect loud shout barge-in
                                preamp = 45.0 * self.sensitivity
                                boosted = np.clip(samples * preamp, -1.0, 1.0).astype(np.float32)
                                self.on_raw_audio(boosted, rms, 0.0, True)
                            except Exception:
                                pass
                        continue

                    # Track quiet floor & apply clean 24-bit AGC pre-amp (~40x) so Silero sees normal speech loudness
                    if not in_speech and rms < self.noise_floor * 2.2:
                        self.noise_floor = 0.96 * self.noise_floor + 0.04 * rms
                        self.noise_floor = max(0.00008, min(0.012, self.noise_floor))

                    # Pre-amp gain scales quiet 24-bit facemic (~0.001..0.01) into Silero's ideal ~0.05..0.5 range
                    preamp = 45.0 * self.sensitivity
                    boosted = np.clip(samples * preamp, -1.0, 1.0).astype(np.float32)
                    prob = float(self._vad(torch.from_numpy(boosted), self.sample_rate).item())
                    self.live_vad_prob = prob

                    if self.on_raw_audio:
                        try:
                            self.on_raw_audio(boosted, rms, prob, False)
                        except Exception:
                            pass

                    if self.duplex_passthrough:
                        self._set_state("hearing" if prob >= self.vad_threshold else "listening")
                        continue

                    # Require BOTH neural Silero speech probability AND energy above floor!
                    min_rms = max(0.00040 / self.sensitivity, self.noise_floor * 2.0)
                    is_voice_frame = (prob >= self.vad_threshold) and (rms >= min_rms)

                    if not in_speech:
                        pre_roll.append(samples)
                        if is_voice_frame:
                            speech_hit_frames += 1
                            if speech_hit_frames >= 2:  # ~64ms instant Wall-E ear-perk trigger!
                                in_speech = True
                                silence_frames = 0
                                speech_frames = list(pre_roll)
                                self._set_state("hearing")
                        else:
                            speech_hit_frames = 0
                            self._set_state("listening")
                    else:
                        speech_frames.append(samples)
                        if prob >= (self.vad_threshold * 0.65) and rms >= (min_rms * 0.6):
                            silence_frames = 0
                        else:
                            silence_frames += 1

                        if silence_frames >= end_silence_frames or len(speech_frames) >= max_speech_frames:
                            clip = np.concatenate(speech_frames)
                            dur_s = len(clip) / float(self.sample_rate)
                            peak = float(np.max(np.abs(clip)))
                            in_speech = False
                            speech_frames = []
                            speech_hit_frames = 0
                            silence_frames = 0
                            pre_roll.clear()
                            self._vad.reset_states()
                            self._set_state("listening")

                            min_peak = 0.0022 / max(0.5, self.sensitivity)
                            if dur_s >= 0.42 and peak >= min_peak:
                                wav_bytes = pcm_to_wav_bytes(clip, self.sample_rate)
                                threading.Thread(
                                    target=self.on_speech_wav,
                                    args=(wav_bytes, dur_s, peak),
                                    daemon=True,
                                ).start()
            except Exception as e:
                logger.warning("facemic loop error: %s", e)
            finally:
                if self._proc is not None:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=1.5)
                    except Exception:
                        pass
                    self._proc = None
                if not self._stop.is_set():
                    self._set_state("reconnecting")
                    self._stop.wait(1.5)
