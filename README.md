# Auralix — AI-Based Stereo-to-3D Spatial Audio Engine

Auralix takes any standard stereo (or mono) song, separates it into named instrument objects (`vocals`, `drums`, `bass`, `guitar`, `piano`, residual synth/strings/percussion layers, and `ambience`) using a **3-stage AI pipeline** (`htdemucs_6s` → HPSS + NMF soft masks → PANNs AudioSet labeling), positions each object in 3D space using acoustic energy/stereo analysis, renders immersive binaural headphone audio using **MIT KEMAR** HRTFs, and rotates the soundfield opposite to real-time head movement (webcam MediaPipe Face Landmarker or optional phone gyroscope over WebSocket).

> **Note:** Auralix is an original, open final-year engineering project. It uses its own open `auralix-scene` JSON format and is not affiliated with, derived from, or compatible with any proprietary commercial spatial format.

---

## Features

- **Custom Block-Based FFT Binaural Engine (`auralix/engine/`)**
  - Loads standard SOFA HRTF datasets (`sofar`), defaulting to **MIT KEMAR** (710 positions, 512 taps, 44.1 kHz).
  - Unit-sphere KD-tree lookup with `nearest` and inverse-distance weighted (`idw`) HRIR interpolation.
  - Overlap-add FFT convolution (`scipy.signal.fftconvolve`), inverse-distance attenuation, distance-dependent air-absorption low-pass filtering, horizontal source spread, room early reflections + damped convolution reverb, and clip-safe peak normalization (`peak <= 1.0`).
- **AI Stem Upmixing (`auralix/ai/`)**
  - Demucs `htdemucs` 4-stem separation with small `segment=5s` default for 4 GB GPUs (RTX 2050 CUDA tested) and automatic CPU fallback.
  - SHA-256 disk caching (`data/cache/`), 30-second preview mode, mono-to-stereo upmix, and Mid/Side + spectral-centroid placement refinement.
- **FastAPI & WebSocket Backend (`auralix/api/`)**
  - REST endpoints for upload, separation, stem streaming, scene GET/PUT, offline MIT KEMAR WAV export, and listening-test CSV persistence.
  - Per-song WebSocket rooms (`/ws/{song_id}`) for live progress, object dragging sync, and head-tracking pose relay.
- **Interactive Hardware-Styled Web UI (`web/`)**
  - `react-three-fiber` 3D stage with listener head, draggable pulsing spheres, distance rings, and cardinal floor labels.
  - Custom SVG rotary knobs, segmented hardware LED meter, real-time waveform & FFT spectrum analyser, equal-power **A/B crossfade** (`Original Stereo` ↔ `Auralix 3D`), **Studio / Eval** blind randomized listening-test page with summary chart and CSV export.
  - Honest HRTF labeling: **`Live: Browser HRTF / Export: MIT KEMAR`** (see [docs/limitations.md](docs/limitations.md)).
- **Real-Time Head Tracking**
  - Webcam tracking with **MediaPipe Face Landmarker** (local version-matched `1.5.0` WASM binaries) + **One Euro filter** + **Calibrate Front**.
  - Optional mobile gyroscope input via `/?mode=gyro&song=<song_id>` over WebSocket (HTTPS required on mobile browsers).

---

## Screenshots

- _Placeholder:_ `docs/screenshots/studio_desktop.png` — Main Studio View (`3D Stage`, `Rotary Knobs`, `Waveform/Spectrum`, `LED Meter`)
- _Placeholder:_ `docs/screenshots/head_tracking.png` — Active MediaPipe Webcam Overlay & `360 Orbit` Preset
- _Placeholder:_ `docs/screenshots/evaluation_view.png` — Blind Randomized A/B Listening Test & Summary Chart

---

## Quick Setup (Windows PowerShell)

### One-Command Setup
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

### Manual Setup
```powershell
# 1. Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 2. Pinned CUDA PyTorch (RTX 2050 / cu126; falls back to CPU automatically if no GPU)
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0+cu126" "torchaudio==2.6.0+cu126" --index-url https://download.pytorch.org/whl/cu126

# 3. Project, API, dev tools, and pinned Demucs
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"
.\.venv\Scripts\python.exe -m pip install "demucs==4.0.1"

# 4. Download MIT KEMAR SOFA HRTF (with open-licensed fallback)
.\.venv\Scripts\python.exe scripts/download_hrtf.py

# 5. Install frontend & copy matching MediaPipe 1.5.0 WASM binaries
cd web
npm install
New-Item -ItemType Directory -Force -Path public/mediapipe/wasm | Out-Null
Copy-Item node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_* public/mediapipe/wasm/ -Force
cd ..
```

---

## Running Auralix

### One-Command Launch (Backend + Frontend in One Terminal)
Double-click **`run.bat`**, or run any of:
```powershell
.\run.bat
# or in PowerShell:
.\scripts\run_dev.ps1
```
Both servers run in one window with `[API]` and `[WEB]` logs, automatically open **`http://localhost:5173`** in your browser once ready, and stop cleanly together on **`Ctrl+C`**.

### Manual Launch
```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\uvicorn.exe auralix.api.app:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Vite frontend
cd web; npm run dev
```

### Offline CLI Binaural Render
```powershell
# Render a single stereo/mono WAV with an Auralix scene JSON
.\.venv\Scripts\python.exe -m auralix data/samples/demo_stereo.wav --out data/samples/demo_binaural.wav --scene data/samples/scene_example.json

# Generate left -> front -> right headphone test sweep
.\.venv\Scripts\python.exe scripts/generate_sweep_test.py

# Run AI separation + initial 3D placement (30s preview)
.\.venv\Scripts\python.exe scripts/separate_demo.py "path/to/song.mp3" --preview
```

### Tests & Benchmarks
```powershell
# Backend tests with coverage
.\.venv\Scripts\python.exe -m pytest --cov=auralix --cov-report=term-missing

# Frontend typecheck, unit tests & production build
cd web; npm run typecheck; npm run test; npm run build

# Measure DSP RTF, room overhead, Demucs speed, and head-tracking latency
.\.venv\Scripts\python.exe scripts/benchmark.py
```

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `M` | Mute / Unmute selected stem |
| `A` | Switch to Original Stereo |
| `B` | Switch to Auralix 3D |
| `Tab` | Toggle A/B monitoring |

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — System Mermaid diagram, `auralix-scene` JSON spec, plain-language DSP/math notes
- [docs/limitations.md](docs/limitations.md) — Honest limitations (live vs export HRTF, generic KEMAR, headphones-only, separation artifacts, latency & HTTPS)
- [docs/evaluation.md](docs/evaluation.md) — Measured benchmarks & listening-test report template

---

## Open Datasets & Licenses

| Component | Source | License |
| :--- | :--- | :--- |
| **MIT KEMAR HRTF** (`mit_kemar_normal_pinna.sofa`) | Bill Gardner & Keith Martin (1994), MIT Media Lab / `sofacoustics.org` | Open academic / free redistribution |
| **Demucs (`htdemucs`)** | Meta Research (`demucs==4.0.1`) | MIT License |
| **PyTorch / torchaudio** | PyTorch Foundation (`2.6.0+cu126`) | BSD-3-Clause |
| **FastAPI / SciPy / NumPy / sofar / soundfile** | PyPI | MIT / BSD-3 / LGPL (`libsndfile`) |
| **React / Vite / Three.js / react-three-fiber / Lucide** | npm | MIT |
| **MediaPipe Tasks Vision** | Google (`@mediapipe/tasks-vision@1.5.0`) | Apache-2.0 |
