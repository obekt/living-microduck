# Living MicroDuck — 100% Local Full-Duplex Autonomous AI Pet Brain for Pollen Robotics MicroDuck

Turn your **[Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck)** into a truly living, talking, improvising, Wall-E–style autonomous robot pet powered **100% locally** — **no cloud API keys, no monthly bills, and zero modifications to your MicroDuck's firmware or filesystem.**

Tell it once by voice — *"Hey ChoCho, if you ever see a beer can, go kick it"* — then stay completely silent and drop a beer can on the floor. Your duck spots it on its own, walks right up to it, glides blind under its beak on 3D odometry down to **8 cm**, kicks it dead-center, laughs, and improvises head tilts, crouches, and commentary in real time.

> [!IMPORTANT]
> **Zero-Touch Hardware Design:** Everything runs on your Mac/PC (or local GPU server) and talks to MicroDuck strictly through its standard built-in APIs — either directly over MicroDuck's **Zero-Pin-Press Native Port `9443` Noise+WebRTC gateway** (using the factory QR card from your box) or over SSH socket forwarding. Nothing is ever written to your robot's read-only filesystem.

---

## Live-Switchable Dual-Brain Architecture

Switch between two completely local multimodal brains **live with one click** inside the Studio web UI (`http://127.0.0.1:8765`) — no restart required:

| Capability | **MiniCPM-o 5.5 Full-Duplex Omni** *(NEW)* | **Gemma 4 E4B Local Multimodal** |
| --- | --- | --- |
| **How it runs** | True **1 Hz continuous full-duplex** video + audio stream via [`llama-omni-server`](https://github.com/OpenBMB/llama.cpp-omni) (local or LAN/Tailscale GPU box) | Single-pass **native audio + vision** turn-based via `llama-server` right on Apple Silicon Mac (~4.9 GB RAM) |
| **Voice output** | **Native end-to-end 24 kHz expressive voice** (zero ASR → LLM → TTS waterfall!) or optional Kokoro toggle | **Kokoro-82M** ONNX 24 kHz TTS |
| **Measured speed** | **350 – 495 ms per 1 s omni unit** (**2× faster than real time**) | **1.0 – 1.6 s** warm per turn |
| **Always watching?** | Continuously ingests every 1 s 640×360 frame + 16 kHz audio live | Autonomous **Auto-Think** mind triggers on new objects, scene changes & curiosity |
| **Unscripted pet freedom** | Improvises free-form `move_head`, `body_pose` (crouch/lean/tilt), `move_beak`, lights & quacks asynchronously *while* walking | Executes 19+ strict GBNF `json_schema` tools + 12-turn action-aware memory |

---

## Highlights & Viral Capabilities

- **True 1 Hz Full-Duplex Living Pet Brain ([MiniCPM-o 5.5](https://github.com/OpenBMB/llama.cpp-omni) in `omni_brain.py`)**
  - Streams live `640×360` head-camera frames + 16 kHz float32 mic audio continuously at 1 Hz over WebSocket with **Silero VAD live noise gating, per-unit automatic gain control (AGC), and hard speaker-echo muting** so ChoCho hears quiet room speech clearly without ever echoing itself.
  - Speaks back in **native 24 kHz MiniCPM-o voice** with synchronized **25 Hz beak lip-sync**, dispatches body actions asynchronously without self-interrupting kicks, and auto-rotates KV sessions cleanly (~2.5 s) so it runs for hours.
  - **Unscripted Pet Primitives:** Exposes low-level body controls (`move_head`, `body_pose` crouch/tilt/lean with guaranteed auto-release safety, `move_beak` yawns/chomps, `set_light`, `quack`, `stop_now`) so your duck invents its own playful reactions that were never hardcoded into scripts.
- **Teachable Autonomous Watch Rules & Always-On Mind (`memory.json` + `living_reflex.py`)**
  - Teach conditional behaviors purely by voice: *"Whenever you see a beer can, go kick it"*, *"If you see a shoe, throw a tantrum"*, or *"If you spot a bottle, dance!"* — stored persistently in `memory.json` (`set_watch_rule`).
  - Even when nobody says a word, ChoCho watches the room on its own, notices newly appearing objects or scene changes, fires your watch rules automatically, or asks curious questions like a real pet.
- **Single-Pass Local Multimodal Fallback ([Gemma 4 E4B](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) in `brain_agent.py`)**
  - Runs 100% on a single MacBook with **unified 16K KV pool + slot 0/1 pinning**, **12-turn action-aware memory**, raw 16 kHz voice + JPEG input (no Whisper hallucination loops), and strict **GBNF `json_schema`** tool calling.
- **80–180 FPS Open-Vocabulary Vision + Exact 3D Floor-Plane Geometry (`YOLOWorld-s` + `geometry3d.py`)**
  - Tracks **any object you name by voice** (*"beer can"*, *"red mug"*, *"shoe"*, *"ball"*, *"person"*) — not restricted to fixed 80-class detectors.
  - Projects floor-contact pixels through MicroDuck's live `frames.camera` (`pos` + `quat`), `safety.gravity`, and `odom.position[2]` to compute **exact `(ahead_m, left_m)` coordinates in meters** at any head angle.
- **Under-Beak 3D Odometry Glide + Close-In Background-Jump Guard (`living_reflex.py`)**
  - Solves the classic biped close-range blind spot: once a target comes within `34 cm` (or crops at the bottom edge of the camera), background false jumps are rejected and ChoCho smoothly glides blind on live 3D odometry dead-reckoning down to **`~8–10 cm`** right in front of its left foot before firing a dead-center `kick_left`.
- **Gravity-Leveled 8×8 ToF Depth + Cyberpunk HUD (`geometry3d.py` + `vision_tracker.py`)**
  - Reprojects all 64 VL53L8CX depth beams using `frames.tof` + `safety.gravity` to strip floor returns dynamically even when pitching down, and renders live centimeter depth dots directly on the camera stream.
- **Always-On Reflexes, Mood & Persistent Grudge Engine (`living_reflex.py`)**
  - **`< 100 ms` Wall-E Attention Perk:** Snaps its head curiously toward your voice with a puppy head-tilt and soft cyan glow the moment speech begins.
  - **Hardware Reflexes & Grudges:** Protests aloud and holds a persistent grudge when picked up (`picked_up`), reacts to falls (`fallen`), startles when a hand enters `< 15 cm` in front of its beak, maintains live face eye contact, and follows you around the room at 20 Hz.
- **Timed Beak Grabbing, Flamingo Balance & Wall-E Stunts (`chocho.py`)**
  - Synchronizes a timed beak open/close curve during `ground_pick` and checks servo joint #9 load (`joints[9] - targets[9] > 1.5°`) to **physically sense whether it caught the object** (pausing lip-sync & glances so it won't drop it!).
  - Supports **one-leg Flamingo balance (`flamingo`)**, choreographed stunts (**`dance`**, **`tantrum`**, **`peekaboo`**, **`investigate`**, **`celebrate`**), MicroDuck's native 50 Hz onboard modes (**`theremin`**, **`laser_chase`**, **`soccer`**, **`wander`**), and 5 personality presets (*Wall-E Living Duck*, *Judgmental Rater Duck*, *Anti-Doomscroll Phone Police*, *Gordon Ramsay Chef Duck*, *Friendly Robot Sidekick*).
- **Zero-Pin-Press Native Port `9443` WebRTC + Studio Web Cockpit (`native_link.py` + `studio.py`)**
  - Connects directly via MicroDuck's Noise (`Noise_NNpsk0_25519_ChaChaPoly_SHA256`) + WebRTC gateway for **30 FPS video + 15 Hz telemetry + ToF + full driving without pressing the 5-second pinhole**, with Click-to-Look on the video feed, Browser/Phone Mic, live Brain Engine switcher, Silero VAD meter, Mood/Grudge bars, and Emergency Stop.

---

## Architecture

```mermaid
flowchart LR
    subgraph Robot["Pollen Robotics MicroDuck (Zero Internal Changes)"]
        CAM["Head Camera + 8x8 ToF + IMU/Odom"]
        ACT["robotd 50Hz Control (Walk, Kick, Pick, Flamingo, Pose, Head, Beak, LED)"]
        AUD["Optional SSH Audio (24-bit facemic + onboard speaker)"]
    end

    subgraph Host["Local Host (Apple Silicon / Linux / LAN GPU)"]
        LINK["Dual Transport: Native Port 9443 WebRTC (No Pin) OR SSH Tunnels"]
        YOLO["YOLOWorld-s (80–180 FPS MPS) + 3D Floor-Ray & Under-Beak Odom Glide"]
        REFLEX["Living Reflex Engine (Auto-Think, Watch Rules, Eye Contact, Mood/Grudge, 20Hz Hunt)"]
        VAD["Silero Neural VAD ONNX (4ms) + AGC + Hard Echo Mute / Browser Mic"]

        subgraph Brains["Live-Switchable Local Brains (Studio UI Toggle)"]
            OMNI["MiniCPM-o 5.5 Full-Duplex (llama-omni-server)\n1Hz Live Vision + Audio + Native 24kHz Voice + Unscripted Body Primitives"]
            GEMMA["Gemma 4 E4B (llama-server Metal/GPU)\n16K KV Slot-Pinned Audio+Vision + GBNF JSON Tools + Kokoro-82M TTS"]
        end

        UI["FastAPI Studio Cockpit (:8765)\nLive 3D HUD · Brain Switcher · Click-to-Look · Controls"]
    end

    CAM --> LINK
    LINK --> YOLO --> REFLEX --> ACT
    AUD --> VAD --> Brains
    YOLO --> Brains
    Brains --> AUD
    Brains --> REFLEX
    REFLEX --> UI
    UI --> Brains
```

---

## Measured Local Performance

| Component | Model / Engine | Hardware | Measured Speed |
| --- | --- | --- | --- |
| **Full-Duplex Omni Brain** *(Vision + Audio + Native 24 kHz Voice + Tools)* | **MiniCPM-o 5.5** (`llama-omni-server`, 1 Hz 640×360) | AMD Ryzen AI Max+ 395 (Strix Halo 128 GB) over Tailscale | **350 – 495 ms / 1 s unit** (**2× real time**) |
| **Local Turn-Based Multimodal Brain** *(Audio + Vision + GBNF Tools)* | **Gemma 4 E4B** (`Q4_0` + `mmproj Q8_0`, Metal 16K KV) | Apple M4 Max (36 GB Unified Memory) | **1.0 – 1.6 s** warm |
| **Open-Vocabulary 3D Object Tracking** | `YOLOWorld-s` (`yolov8s-worldv2.pt`, MPS 640×360) | Apple M4 Max | **80 – 181 FPS** (`5.5 – 12 ms`) |
| **Neural Voice Activity Detection** | `Silero VAD v6` ONNX (32 ms frames) | Apple M4 Max | **4 ms** load, `< 1 ms`/frame |
| **Expressive Local TTS (Gemma / optional Omni)** | `Kokoro-82M` int8 ONNX (24 kHz) | Apple M4 Max | **75 – 500 ms** per line |
| **Living Reflex & Attention Perk** | Local 8 Hz vision + 20 Hz motion keeper | Apple M4 Max | **`< 100 ms`** voice perk |

---

## Quickstart

### 1. Prerequisites
- **macOS (Apple Silicon recommended)** or **Linux**
- **Python 3.12+**, **[llama.cpp (`llama-server`)](https://github.com/ggml-org/llama.cpp)** (`brew install llama.cpp` on macOS) for local Gemma 4 mode, and `sshpass` (`brew install hudochenkov/sshpass/sshpass`) if using optional SSH onboard audio.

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
Edit `.env` with your robot's local IP (`DUCK_HOST`):
- **Option A — Zero-Pin-Press Mode (Recommended):** Scan the factory QR pairing card from your MicroDuck box (`md1:<robot-id>:<64-hex-chars>`) and paste it into `DUCK_SETUP_CODE` (or paste it directly inside the Studio web UI!). You get instant 30 FPS WebRTC video, ToF, 3D floor-ray tracking, driving, and Browser/Phone Mic voice with **no 5-second pinhole press**.
- **Option B — Onboard Head Mic & Onboard Speaker (Optional SSH):** Hold MicroDuck's face RESET pinhole for 5 seconds until it quacks to open SSH for 30 minutes (active tunnels stay open past 30 min). `start.sh` automatically opens the multiplexed SSH ControlMaster for ChoCho's 24-bit `facemic` and onboard `aplay` speaker. *(Option A and Option B work seamlessly together!)*

### 4. (Optional) Enable MiniCPM-o 5.5 True 1 Hz Full-Duplex Omni Brain
Run **[OpenBMB `llama-omni-server`](https://github.com/OpenBMB/llama.cpp-omni)** with MiniCPM-o 5.5 (on your local machine or a GPU/unified-memory box on your LAN/Tailscale on port `19095`), then either:
- **Live-switch inside the Studio Web UI** (`🧠 Brain Engine` bar → select **MiniCPM-o 5.5 Full-Duplex**, enter `ws://<server-ip>:19095/backend`, choose **Native 24 kHz Voice** or **Kokoro**, click **Switch**), **or**
- **Boot directly into MiniCPM-o 5.5** in `.env` (skips launching local Gemma 4 `llama-server` to save Mac RAM):
  ```env
  CHOCHO_BRAIN=minicpm_omni
  MINICPM_OMNI_URL=ws://192.168.1.100:19095/backend
  MINICPM_VOICE_MODE=native
  ```

### 5. Launch!
```bash
./start.sh
```
Open **http://127.0.0.1:8765** in your browser!

---

## Viral Demos & Things to Try by Voice

| Say / Do This | What Happens |
| --- | --- |
| *"Hey ChoCho, if you ever see a beer can, go kick it!"* → *(stay silent, place a can on the floor)* | Saves a persistent watch rule (`set_watch_rule`), spots the can autonomously, glides under-beak on 3D odometry to **~8 cm**, and fires a dead-center `kick_left`! |
| *(Just sit quietly in Full-Duplex MiniCPM-o mode and show it random objects)* | Watches continuously at 1 Hz, reacts naturally in its native voice, tilts its head, crouches to peek closer, or asks what you're holding |
| *"Stand on one leg!"* / *"Do a flamingo!"* | Runs the one-leg **`flamingo`** balance trick! |
| *"Find the beer can and kick it!"* | 80+ FPS open-vocab search → 3D `(ahead_m, left_m)` homing → Under-Beak Odom Glide → balanced kick |
| *"Pick up that sock!"* | Homes in to 14 cm → timed beak open/close during `ground_pick` → checks physical servo grip |
| *"Hey ChoCho, dance for me!"* | Rainbow LED strobe, rhythmic head bobs, wiggle twists, `excited` + `wheee` |
| *"Throw a tantrum!"* | Angry red flash, alarm squawk, turns 135° away, peeks back over its shoulder |
| *"Play peekaboo!"* | Crouches low with soft blue light, peeks left/right, pops back up with `coo` |
| *"Follow me around the room!"* | Smooth 20 Hz duckling follow mode (interrupt anytime by saying *"Stop!"*) |
| *"Turn on theremin!"* / *"Chase the laser!"* | MicroDuck's native 50 Hz ToF theremin (wave your hand in front of its beak to sing) or laser chase |
| *"Remember that the keys are on the table."* | Saved permanently in local `memory.json` across restarts |
| *(Pick the duck up with your hands)* | Instant protest + red flash + persistent **Grudge** until you apologize! |

---

## Repository Structure

| File | Purpose |
| --- | --- |
| [omni_brain.py](omni_brain.py) | **MiniCPM-o 5.5 True 1 Hz Full-Duplex Omni Pet Brain** (`llama-omni-server` WS client, Silero VAD gate + AGC + hard echo mute, native 24 kHz TTS, async unscripted pet tools & KV auto-rotation) |
| [brain_agent.py](brain_agent.py) | **Gemma 4 E4B Local Multimodal Brain** (16K KV slot-pinned audio+vision, strict GBNF `json_schema` tools, 12-turn action memory, watch rules & embodied pet primitives) |
| [studio.py](studio.py) | FastAPI backend, MJPEG 3D HUD stream, WebSocket timeline, **Live Brain Engine switcher**, Click-to-Look, Browser Mic & web cockpit |
| [living_reflex.py](living_reflex.py) | Autonomous Auto-Think mind, Watch Rules executor, Mood/Grudge engine, `<100ms` voice perk, live eye contact, hardware reflexes, stunts & Under-Beak 3D Odom Kick Glide |
| [geometry3d.py](geometry3d.py) | Quaternion 3D floor-plane ray projection, gravity-leveled ToF + HUD dots, beak grip monitor & persistent sightings/rules memory |
| [native_link.py](native_link.py) | Zero-Pin-Press MicroDuck port `9443` `Noise_NNpsk0` + WebRTC video & JSON-RPC DataChannel client |
| [chocho.py](chocho.py) | Dual-transport robot controller (Native Port `9443` + SSH fallback), timed beak pick, odometry turn, stall detection & RL skills |
| [chocho_audio.py](chocho_audio.py) | 24-bit `facemic` + Silero Neural VAD ONNX + Kokoro-82M & native 24 kHz float32 onboard speaker playback with 25 Hz lip-sync |
| [vision_tracker.py](vision_tracker.py) | Thread-safe Apple Silicon MPS `YOLOWorld-s` open-vocabulary tracker + 3D HUD renderer |
| [start.sh](start.sh) | One-command launcher for SSH tunnels, optional Gemma 4 E4B `llama-server`, and Studio UI |
| [scripts/download_models.py](scripts/download_models.py) | Automatic downloader for Gemma 4 E4B, Kokoro-82M, and YOLOWorld-s weights |

---

## Safety Notes

- **Always run Floor Mode on a clear floor**, never on a high table or near stairs. Toggle **Floor Mode OFF** in Studio when testing on a desk to lock out walking, turning, sitting, and kicks while keeping head tracking, emotions, lights, and voice active.
- **Keep Emergency Stop handy:** Click **🛑 STOP** in Studio or say *"Stop"* anytime to immediately halt all motors and cancel active hunts/stunts.

## Acknowledgments & Credits

- Built for **[Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck)** (independent community project, not affiliated with or endorsed by Pollen Robotics).
- Inspired in part by **[quack-the-microduck](https://github.com/cagataycali/quack-the-microduck)** for its clean documentation of MicroDuck's port `9443` Noise+WebRTC protocol, 3D floor-ray projection, gravity-leveled ToF geometry, and timed beak grip sensing.
- Powered 100% locally by **[MiniCPM-o 5.5 / llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni)**, **[Gemma 4 E4B](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)**, **llama.cpp**, **YOLOWorld**, **Silero VAD**, and **Kokoro-82M**.

## License

MIT License — see [LICENSE](LICENSE).
