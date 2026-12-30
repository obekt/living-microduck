# Living MicroDuck — 100% Local Autonomous AI Brain for Pollen Robotics MicroDuck

Turn your **[Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck)** into an autonomous, talking, Wall-E–style living robot powered **100% locally** on Apple Silicon (or Linux + GPU) — **no cloud API keys, no monthly bills, and zero modifications to your MicroDuck's firmware or filesystem.**

Talk to your MicroDuck naturally, watch it perk its head toward your voice in `< 100 ms`, maintain live eye contact, track **any object you name by voice** at 80–180 FPS with exact **3D floor-plane distance estimation**, hold playful grudges when picked up, kick or grab objects with timed beak grip sensing, dance, throw tantrums, and stream a real-time cyberpunk **AI Vision + 3D ToF Depth HUD** straight from its head camera.

> [!IMPORTANT]
> **Zero-Touch Hardware Design:** Everything runs on your Mac/PC and communicates with MicroDuck strictly through its standard built-in APIs — either directly over MicroDuck's **Zero-Pin-Press Native Port `9443` Noise+WebRTC gateway** (using the factory QR card from your box) or over SSH socket forwarding. Nothing is ever written to your robot's read-only filesystem.

---

## Highlights & Features

- **Single-Pass Local Multimodal Brain ([Gemma 4 E4B](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) via `llama-server`)**
  - Feeds **raw 16 kHz voice audio + live head-camera JPEG + 3D sensor context + mood/grudge state** into Gemma 4 E4B in **one single ~1.0–1.5 s pass** with strict **GBNF `json_schema`** structured tool calling.
  - Hears real vocal tone directly (no Whisper hallucination loops!) with automatic noise & prompt-echo filtering and optional wake-word gating (`"ChoCho"` + 25 s active conversation window).
- **80–180 FPS Open-Vocabulary Vision + Exact 3D Floor-Plane Geometry (`YOLOWorld-s` + `geometry3d.py`)**
  - Spots **any object you name by voice** (*"beer can"*, *"red mug"*, *"shoe"*, *"ball"*, *"person"*) — not limited to fixed 80-class detectors.
  - Projects bounding-box floor contact through MicroDuck's live `frames.camera` (`pos` + `quat`), `safety.gravity`, and `odom.position[2]` to compute **exact `(ahead_m, left_m)` coordinates in meters** from the trunk at any head angle.
- **Gravity-Leveled 8×8 ToF Depth + Projected HUD Dots (`geometry3d.py` + `vision_tracker.py`)**
  - Reprojects all 64 VL53L8CX depth beams using `frames.tof` + `safety.gravity` to strip floor returns dynamically even when the head pitches down, and overlays live centimeter depth dots directly onto the camera stream.
- **Always-On Living Reflexes, Mood & Grudge Engine (`living_reflex.py`)**
  - **`< 100 ms` Wall-E Attention Perk:** The millisecond Silero VAD hears your voice begin, the duck snaps its head curiously toward you with a puppy head-tilt and soft cyan glow, followed by subtle thinking micro-bobs and talk-while-acting.
  - **Voice Interrupts Anytime:** Speaking during a search or stunt cleanly aborts it and switches to your new command.
  - **Hardware Reflexes & Persistent Grudges:** Protests aloud and gains grudge when picked up (`picked_up`), reacts to falls (`fallen`), startles when a hand enters `< 15 cm` in front of its beak, and carries that attitude into Gemma 4 until you apologize or compliment it.
  - **Live Eye Contact & 20 Hz Smooth Follow-Me:** Tracks faces with organic curiosity tilts and follows you around the room smoothly with a continuous 20 Hz velocity-keeper (zero deadman stutter).
- **Timed Beak Grabbing + Physical Grip Sensing (`chocho.py` + `geometry3d.py`)**
  - Synchronizes a timed beak open/close curve (`0.0s open → 1.4s open → 1.65s shut`) during `ground_pick`, then monitors servo joint #9 (`joints[9] - targets[9] > 1.5°`) to **physically sense whether the duck caught an object in its beak** (automatically pausing idle glances and lip-sync so it doesn't drop it!).
- **Choreographed Wall-E Stunts + Native 50 Hz MicroDuck Superpowers**
  - Multi-beat stunts triggered by voice or one click: **`dance`**, **`tantrum`**, **`peekaboo`**, **`investigate`**, **`celebrate`**.
  - Voice & one-click triggers for MicroDuck's built-in 50 Hz onboard modes: **`theremin`** (wave your hand in front of its beak to play notes), **`laser_chase`**, **`soccer`**, and **`wander`**.
  - 5 built-in personality presets: *Wall-E Living Duck*, *Judgmental Rater Duck*, *Anti-Doomscroll Phone Police* (instant cell-phone vision trigger!), *Gordon Ramsay Chef Duck*, and *Friendly Robot Sidekick*.
- **Zero-Pin-Press Native Port `9443` WebRTC + Studio Web Cockpit (`native_link.py` + `studio.py`)**
  - Connects directly to MicroDuck's built-in Noise (`Noise_NNpsk0_25519_ChaChaPoly_SHA256`) + WebRTC gateway for **30 FPS live video + 15 Hz telemetry + ToF + full driving without pressing the 5-second pinhole!**
  - Interactive browser UI (`http://127.0.0.1:8765`) with **Click-to-Look** directly on the live camera feed, **Browser/Phone Mic** (works with zero SSH), **Persistent Sightings & Notes Memory** (`memory.json`), live Silero VAD meter, Mood/Grudge bars, and emergency stop.

---

## Architecture

```mermaid
flowchart LR
    subgraph Robot["Pollen Robotics MicroDuck (Zero Internal Changes)"]
        CAM["Head Camera + 8x8 ToF + IMU/Odom"]
        ACT["robotd 50Hz Control (Walk, Kick, Pick, Emotions, LED, Beak)"]
        AUD["Optional SSH Audio (24-bit facemic + onboard speaker)"]
    end

    subgraph Mac["Local Host (Apple Silicon / Linux GPU)"]
        LINK["Dual Transport: Native Port 9443 WebRTC (No Pin) OR SSH Tunnels"]
        YOLO["YOLOWorld-s (80–180 FPS MPS) + 3D Floor-Ray & ToF Projection"]
        REFLEX["Living Reflex Engine (Eye Contact, Mood/Grudge, 20Hz Follow/Hunt, Stunts)"]
        VAD["Silero Neural VAD ONNX (4ms) / Browser Mic"]
        GEMMA["Gemma 4 E4B (llama-server Metal GPU)\nNative Audio + Vision + GBNF JSON Tools"]
        TTS["Kokoro-82M ONNX TTS + 25Hz Beak Lip-Sync"]
        UI["FastAPI Studio Cockpit (:8765)\nLive 3D HUD · Click-to-Look · Controls"]
    end

    CAM --> LINK
    LINK --> YOLO --> REFLEX --> ACT
    AUD --> VAD --> GEMMA
    YOLO --> GEMMA
    GEMMA --> TTS --> AUD
    GEMMA --> REFLEX
    REFLEX --> UI
    UI --> GEMMA
```

---

## Measured Local Performance (Apple M4 Max, 36 GB Unified Memory)

| Component | Model / Engine | Measured Speed |
| --- | --- | --- |
| Multimodal Brain (Audio + Vision + JSON Tools) | Gemma 4 E4B (`Q4_0` + `mmproj Q8_0`, Metal) | **1.0 – 1.6 s** warm |
| Open-Vocabulary Object Tracking | `YOLOWorld-s` (`yolov8s-worldv2.pt`, MPS 640×360) | **80 – 181 FPS** (`5.5–12 ms`) |
| Neural Voice Activity Detection | `Silero VAD v6` ONNX (32 ms frames) | **4 ms** load, `< 1 ms`/frame |
| Expressive Local TTS | `Kokoro-82M` int8 ONNX (24 kHz) | **75 – 500 ms** per line |
| Living Reflex & Attention Perk | Local 8 Hz vision + 20 Hz motion keeper | **`< 100 ms`** voice perk |

---

## Quickstart

### 1. Prerequisites
- **macOS (Apple Silicon recommended)** or **Linux**
- **Python 3.12+**, **[llama.cpp (`llama-server`)](https://github.com/ggml-org/llama.cpp)** (`brew install llama.cpp` on macOS), and `sshpass` (`brew install hudochenkov/sshpass/sshpass`) if using optional SSH onboard audio.

### 2. Install Dependencies & Download Local Models
```bash
git clone https://github.com/obekt/living-microduck.git
cd living-microduck

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Downloads Gemma 4 E4B (~4.9 GB), Kokoro-82M (~115 MB), and YOLOWorld-s (~25 MB)
python scripts/download_models.py
```

### 3. Configure Your MicroDuck
```bash
cp .env.example .env
```
Edit `.env` with your robot's local IP address (`DUCK_HOST`):
- **Option A — Zero-Pin-Press Mode (Recommended):** Scan the factory QR pairing card from your MicroDuck box (`md1:<robot-id>:<64-hex-chars>`) and paste it into `DUCK_SETUP_CODE` (or paste it directly inside the Studio web UI!). You get instant 30 FPS WebRTC video, ToF, 3D floor-ray tracking, driving, and Browser/Phone Mic voice with **no 5-second pinhole press**.
- **Option B — Onboard Head Mic & Onboard Speaker (Optional SSH):** Hold MicroDuck's face RESET pinhole for 5 seconds until it quacks to open SSH for 30 minutes (active tunnels stay open past 30 min). `start.sh` automatically opens the multiplexed SSH ControlMaster for ChoCho's 24-bit `facemic` and onboard `aplay` speaker. *(You can use Option A and Option B together!)*

### 4. Launch!
```bash
./start.sh
```
Open **http://127.0.0.1:8765** in your browser!

---

## Things to Try by Voice

| Say This | What Happens |
| --- | --- |
| *"Hey ChoCho, dance for me!"* | Rainbow LED strobe, rhythmic head bobs, wiggle twists, `excited` + `wheee` |
| *"Throw a tantrum!"* | Angry red flash, alarm squawk, turns 135° away, peeks back over its shoulder |
| *"Play peekaboo!"* | Crouches low with soft blue light, peeks left/right, pops back up with `coo` |
| *"Follow me around the room!"* | Smooth 20 Hz duckling follow mode (interrupt anytime by saying *"Stop!"*) |
| *"Find the beer can and kick it!"* | 80+ FPS open-vocab search → 3D `(ahead_m, left_m)` homing → balanced kick |
| *"Pick up that sock!"* | Homes in to 14 cm → timed beak open/close during `ground_pick` → checks physical grip |
| *"Turn on theremin!"* | MicroDuck's native 50 Hz ToF theremin — wave your hand in front of its beak to sing |
| *"Chase the laser!"* | Native 50 Hz laser dot chase mode |
| *"Remember that the keys are on the table."* | Saved permanently in local `memory.json` across restarts |
| *(Pick the duck up with your hands)* | Instant protest + red flash + persistent **Grudge** until you apologize! |

---

## Repository Structure

| File | Purpose |
| --- | --- |
| [studio.py](studio.py) | FastAPI backend, MJPEG 3D HUD stream, WebSocket timeline, Click-to-Look, Browser Mic & web UI |
| [brain_agent.py](brain_agent.py) | Gemma 4 E4B Native Audio+Vision planner with strict GBNF `json_schema` tools & Wall-E persona |
| [living_reflex.py](living_reflex.py) | Mood/Grudge engine, `<100ms` voice perk, live eye contact, hardware reflexes, stunts & 3D hunt/follow |
| [geometry3d.py](geometry3d.py) | Quaternion 3D floor-plane ray projection, gravity-leveled ToF + HUD dots, beak grip monitor & sightings memory |
| [native_link.py](native_link.py) | Zero-Pin-Press MicroDuck port `9443` `Noise_NNpsk0` + WebRTC video & JSON-RPC DataChannel client |
| [chocho.py](chocho.py) | Dual-transport robot controller (Native Port `9443` + SSH fallback), timed beak pick, odometry turn & stall detection |
| [chocho_audio.py](chocho_audio.py) | 24-bit `facemic` + Silero Neural VAD ONNX + Kokoro-82M TTS onboard speaker & 25 Hz lip-sync |
| [vision_tracker.py](vision_tracker.py) | Thread-safe Apple Silicon MPS `YOLOWorld-s` open-vocabulary tracker + 3D HUD renderer |
| [start.sh](start.sh) | One-command launcher for tunnels, Gemma 4 E4B `llama-server`, and Studio UI |
| [scripts/download_models.py](scripts/download_models.py) | Automatic downloader for Gemma 4 E4B, Kokoro-82M, and YOLOWorld-s weights |

---

## Safety Notes

- **Always run Floor Mode on a clear floor**, never on a high table or near stairs. Toggle **Floor Mode OFF** in Studio when testing on a desk to lock out walking, turning, sitting, and kicks while keeping head tracking, emotions, lights, and voice active.
- **Keep Emergency Stop handy:** Click **🛑 STOP** in Studio or say *"Stop"* anytime to immediately halt all motors and cancel active hunts/stunts.

## Acknowledgments & Credits

- Built for **[Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck)** (independent community project, not affiliated with or endorsed by Pollen Robotics).
- Inspired in part by **[quack-the-microduck](https://github.com/cagataycali/quack-the-microduck)** for its clean documentation of MicroDuck's port `9443` Noise+WebRTC protocol, 3D floor-ray projection, gravity-leveled ToF geometry, and timed beak grip sensing.
- Powered locally by **Gemma 4 E4B**, **llama.cpp**, **YOLOWorld**, **Silero VAD**, and **Kokoro-82M**.

## License

MIT License — see [LICENSE](LICENSE).
