# Auralix — AI-Based Stereo-to-3D Spatial Audio Engine

Auralix takes any standard stereo (or mono) song, separates it into named instrument objects (`vocals`, `drums`, `bass`, `guitar`, `piano`, residual synth/strings/percussion layers, and `ambience`) using a **3-stage AI pipeline** (`htdemucs_6s` → HPSS + NMF soft masks → PANNs `Cnn14` AudioSet labeling), positions each object in 3D space using acoustic energy/stereo analysis, renders binaural headphone audio using diffuse-field equalized **MIT KEMAR** HRTFs (or non-HRTF equal-power stereo panning for loudspeakers), and rotates the soundfield opposite to real-time head movement (webcam MediaPipe Face Landmarker or optional phone gyroscope over WebSocket).

> **Independence Notice:** Auralix is an original, open final-year engineering project. It uses its own open `auralix-scene` JSON format and open **ITU-R BS.2076-2 ADM XML** metadata export. It is not affiliated with, derived from, or compatible with any proprietary commercial spatial audio format.

---

## Key Features

### 1. 3-Stage AI Upmixing (`auralix/ai/`)
- **No catch-all `"Other"` stem anywhere** in code, `scene.json`, UI, or exports.
- **Stage 1/3 — Demucs `htdemucs_6s`:** Separates `vocals`, `drums`, `bass`, `guitar`, `piano`, and computes the exact additive residual (`original - sum(stage1)`). Tuned for low heat & 4 GB VRAM (`fp16` on CUDA, `inference_mode`, `segment_seconds=5`, `overlap=0.1`, `shifts=0`).
- **Stage 2/3 — Lightweight CPU DSP Residual Split:** Uses `librosa` HPSS + `scikit-learn` NMF with soft Wiener masks to split the residual into named stereo groups (`residual_groups=3`: e.g. pads/synth, strings, high percussion) plus `Ambience`, preserving exact additive reconstruction SNR (`~147 dB` on real music).
- **Stage 3/3 — PANNs `Cnn14` AudioSet Labeling:** Maps predictions to friendly instrument names with a **`0.25` confidence threshold** (`tagger_confidence_threshold: 0.25`), descriptive acoustic fallbacks for weak/generic predictions, and role-locking so Stage 1 Demucs stems (`Vocals`, `Drums`, `Bass`, `Guitar`, `Piano`) never lose their basic type due to low scores or bleed.
- **CPU / CUDA Parity & Power-Aware Mode:** Detects AC vs. battery power on Windows laptops. Only `device`, `fp16`, and CPU thread caps change across devices; **`segment_seconds`, `overlap`, `shifts`, and `residual_groups` stay identical on CPU and CUDA** (never downgraded silently; CUDA OOM raises a clear error). All four parameters plus `tagger_confidence_threshold` are tracked in the SHA-256 disk cache key and `metadata.json`.
- **Input Safeguards & Preview Mode:** Supports `.wav`, `.flac`, `.ogg`, `.mp3`, `.m4a`, `.aac`; handles mono-to-stereo upmix, rejects `< 1 s` or invalid files with clear messages, and supports 30-second preview mode.

### 2. Core Spatial Engine & Dynamic Rendering (`auralix/engine/`)
- **Custom Block-Based FFT Binaural Renderer (`renderer.py`):**
  - Loads standard SOFA HRTF datasets via `sofar`, defaulting to **MIT KEMAR** (`mit_kemar_normal_pinna.sofa`, 710 positions, 512 taps, 44.1 kHz) with **diffuse-field equalization (DF-EQ)** and gentle high-shelf correction.
  - Unit-sphere KD-tree lookup (`nearest` or `idw` k-nearest interpolation), overlap-add FFT convolution (`scipy.signal.fftconvolve`), inverse-distance attenuation (`1/d`), gentle air absorption (begins beyond `4.0 m`), horizontal source spread, and stereo-width dual virtual sources.
  - **Low-frequency HRTF bypass:** Zero-phase 4th-order Linkwitz-Riley crossover at `150 Hz` (`< 150 Hz` bypasses HRTF directly to both ears for tight bass).
- **Dynamic Spherical-Arc Keyframe Renderer (`dynamic_renderer.py`):**
  - Moves keyframed objects smoothly along **shortest spherical arcs** (preferring the front arc on exact `180°` opposite moves so sources never pass through the listener's head, preserving rear moves behind the listener, and handling vertical poles).
  - Uses exact periodic-Hann **Constant Overlap-Add (COLA)** (`block=2048, hop=1024`) with **full convolution tails** (`N + num_taps - 1`) for HRTF, and linearly ramped equal-power gains (`sub_block=512`) for Speakers mode.
  - Matches static `BinauralRenderer` (`> 100 dB` SNR) and `render_stereo_speaker_scene` (`> 120 dB` SNR) without modifying `renderer.py`.
- **Room Acoustics (`room.py`):** Early reflections + exponentially decaying damped tail with **L2 unity convolution energy normalization** and Gardner-style non-uniform partitioned convolution (`partitioned_conv.py`).
- **Content Modes & Controls:** `music` / `film` / `podcast` mode profiles, dialogue enhancement + sidechain ducking, per-object distance zones (`off`/`near`/`mid`/`far`), divergence, chorus-widening keyframes (`dynamics_auto.py`), and `spatial_amount` dry/wet blend.
- **ADM XML Export (`adm_export.py`):** Exports open **ITU-R BS.2076-2 ADM XML** metadata, inserting an explicit front-hemisphere midpoint keyframe on exact `180°` opposite pairs to match WAV export.

### 3. Output Tuning, Detail & Loudness Discipline
- **10-Band Parametric EQ & AutoEq Import (`eq_math.py`, `outputTuning.ts`):** Frequency, gain, and Q per band with frequency-response graph, bypass switch, honest *Starting Point* presets (`Headphones`, `Earbuds`, `Speakers`), 512-point combined-peak auto-headroom, non-stacking AutoEq preamp handling, and include/exclude EQ toggle for WAV export.
- **Separate Non-HRTF Speakers Path (`output_tuning.py`):** `Speakers` skips HRTF completely and uses equal-power stereo panning with distance attenuation — identical math in Python and browser.
- **Shared `AudioWorklet` Look-Ahead True-Peak Limiter (`true_peak_limiter.py`, `truePeakLimiterCore.js`):** ITU-R BS.1770-4 symmetric **4×12 (48-tap) Blackman-sinc** oversampling, `2.0 ms` look-ahead, monotonic attack ramp, `65 ms` release, capped at **`-1.0 dBTP`**. One shared JS module powers both the live `AudioWorklet` and Vitest.
- **Detail Control (`detail.py`, `detailProcessorCore.js`):** Gentle 3-band LR4 upward compression (`0–100%`, default `0%`) with noise gate threshold and optional side lift, shared across live playback and export.
- **Consistent Loudness & Hot-Master Protection:**
  - API (`/render`), CLI (`python -m auralix`), and QA CLI (`python -m auralix.qa`) all follow the same rule: `loudness_match=(scene.loudness_mode == "match")` and resample mismatched reference sample rates (e.g. `48 kHz` → `44.1 kHz`) via `resample_poly` instead of dropping them silently.
  - On hot masters (e.g. `+1.5 dBTP` commercial MP3s), Auralix **never pushes harder into the `-1.0 dBTP` limiter** — it caps pre-limiter gain using 8× oversampled peak headroom and lowers the **Original** in live A/B (`computeAbMatchScales`) and QA comparisons while preserving all raw figures.

### 4. Interactive Hardware-Styled Web UI (`web/`)
- **Design System:** `Syne` headings, `DM Sans` body, `JetBrains Mono` tabular readouts, near-black `#0B0B0E` surface with single Amber `#FFB347` accent, 1px borders, custom SVG rotary knobs, segmented LED meters.
- **3D Stage (`react-three-fiber`):** Listener head, draggable loudness-pulsing stem spheres, distance rings, floor grid, `360° Auto-Orbit`, and camera presets.
- **Controls & Meters:** Left panel (upload, play/pause, timeline scrubber, mute/solo, Cloud Mode toggle), Right panel (rotary knobs, room, EQ response graph, AutoEq import, `Detail`, scene save/load, WAV & ADM XML export), Bottom dock (waveform, FFT spectrum, LED meter), Top bar (smooth A/B switch, honest **`Live: Browser HRTF / Export: MIT KEMAR`** or **`Stereo Pan`** badge, latency readout, CUDA/CPU badge).
- **Real-Time Head Tracking:** Webcam **MediaPipe Face Landmarker** (local WASM binaries) + **One Euro filter** + **Calibrate Front**, plus optional mobile gyroscope over WebSocket (`/?mode=gyro&song=<song_id>`, HTTPS required on mobile browsers).
- **Blind A/B Listening Test (`Eval` view):** Randomized X/Y playback, `1–5` Immersion/Clarity/Naturalness ratings, summary chart, and CSV persistence recording `spatial_amount`, `detail_enabled`, `detail_amount`, `preset`, and `lufs_match_ab` on every trial (auto-upgrades older CSV headers).

### 5. Optional Cloud Mode — Kaggle Batch Jobs (`auralix/cloud/`)
- **Off by default (`cloud.enabled: false`).** Runs the **exact same packaged Python engine** inside a private Kaggle notebook with allowlist packaging, secret-guard blocking credentials, engine version hashing, SHA-256 download verification, separate queue/processing timeouts, cancel-never-falls-back safety, and manual dataset cleanup.
- **Verified Status (Phase 1):**
  - **Kaggle CPU parity is verified end to end** (`30 s` `Ashke.mp3`, `htdemucs_6s`, `seg=5, overlap=0.10, shifts=0, residual_groups=3`, `torch 2.11.0+cpu` vs. local `torch 2.6.0`): all 7 stems passed SHA-256 checks (`SNR 147.59 dB`) and matched local CPU `fp32` at **`80.91–127.66 dB` SNR** (`MaxDiff ≤ 0.000005`, `ΔRMS 0.00 dB`).
  - **Kaggle T4 GPU execution is currently untested** (queued past timeout on initial attempt).
  - **Cloud Mode Phase 2 (Cloud Export) has not been started.**

### 6. Objective QA Report CLI (`auralix/qa.py`)
Single command generating Markdown + JSON reports with **6 objective metrics** and a mandatory **"What Each Result Can and Can't Prove"** table:
- Integrated Loudness — **Raw & Matched A/B** (`LUFS` / `ΔLU`, ITU-R BS.1770-4)
- **Independent 8× Kaiser-windowed True Peak** (`dBTP`)
- **Stem Reconstruction SNR** (`dB`)
- **Mono Fold-Down Loss** (`Original`, `Render`, and `Difference` in `dB`)
- **IACC** (`±1 ms` peak normalized interaural cross-correlation)
- **Processing Time (`s`) & Real-Time Factor (`RTF`)**

---

## Architecture

```text
auralix/
  engine/       Core DSP (coords, hrtf, filters, renderer, dynamic_renderer,
                room, partitioned_conv, clarity, eq_math, output_tuning,
                true_peak_limiter, detail, dialogue, dynamics_auto,
                adm_export, head_tracking, scene)
  ai/           3-stage AI upmixing (separator, residual_splitter, labeler,
                analyzer, placement, modes)
  api/          FastAPI REST server, job runner, and WebSocket hub
  cloud/        Optional Kaggle Cloud Mode Phase 1 (packaging, client,
                runner_script, manager)
  qa.py         Objective QA report CLI (LUFS, 8x dBTP, SNR, mono loss, IACC, RTF)
  system.py     Power-aware device detection (AC/CUDA vs battery/CPU parity)
  config.py     Typed YAML configuration loader (no hard-coded paths)
web/            React + Vite + TypeScript + react-three-fiber + Web Audio API + Tailwind
tests/          130 Python pytest tests (Vitest covers 27 frontend tests across 6 files)
scripts/        Setup, one-command launcher, HRTF download, proof/benchmark scripts
docs/           Architecture, limitations, evaluation, output tuning, comparison report
data/           Runtime directories (audio, caches, SOFA HRTFs & CSV results are gitignored)
```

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

# 2. Pinned CUDA PyTorch (RTX 2050 / cu126; CPU fallback works automatically)
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0+cu126" "torchaudio==2.6.0+cu126" --index-url https://download.pytorch.org/whl/cu126

# 3. Project, API, dev tools, and pinned Demucs
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"
.\.venv\Scripts\python.exe -m pip install "demucs==4.0.1"

# 4. Download MIT KEMAR SOFA HRTF (with open-licensed fallback)
.\.venv\Scripts\python.exe scripts/download_hrtf.py

# 5. Install frontend & copy matching MediaPipe WASM binaries
cd web
npm install
New-Item -ItemType Directory -Force -Path public/mediapipe/wasm | Out-Null
Copy-Item node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_* public/mediapipe/wasm/ -Force
cd ..
```

*(Optional Kaggle Cloud Mode: install `pip install -e ".[cloud]"` and authenticate via `kaggle auth login` or `~/.kaggle/kaggle.json`. Never commit tokens.)*

---

## Running Auralix

### One-Command Launch (Backend + Frontend in One Terminal)
Double-click **`run.bat`**, or run:
```powershell
.\scripts\run_dev.ps1
```
Opens **`http://localhost:5173`** automatically once both API (`:8000`) and Vite (`:5173`) are ready, and shuts down cleanly on **`Ctrl+C`**.

### Manual Launch
```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\uvicorn.exe auralix.api.app:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Vite frontend
cd web; npm run dev
```

### CLI Tools
```powershell
# Offline spatial render (HRTF or Speakers per scene.json)
.\.venv\Scripts\python.exe -m auralix input.wav --out output.wav --scene scene.json --stems-dir path/to/stems

# Objective QA report (Markdown + JSON)
.\.venv\Scripts\python.exe -m auralix.qa input.mp3 --scene scene.json --stems-dir path/to/stems --out qa_report.md --json-out qa_report.json

# Verify dynamic spherical-arc keyframe rendering before/after
.\.venv\Scripts\python.exe scripts/prove_static_keyframes.py --mode both

# Generate left -> front -> right headphone sweep test
.\.venv\Scripts\python.exe scripts/generate_sweep_test.py

# Benchmark DSP RTF, room overhead, Demucs speed, and head-tracking latency
.\.venv\Scripts\python.exe scripts/benchmark.py
```

### Automated Tests
```powershell
# Python test suite (130 tests)
.\.venv\Scripts\python.exe -m pytest -q

# Frontend typecheck, unit tests (27 tests), and production build
cd web; npm run typecheck; npm run test; npm run build
```

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `M` | Mute / Unmute selected stem |
| `L` | Loop toggle |
| `O` | 360° Auto-Orbit toggle |
| `A` / `B` | Switch Original Stereo / Auralix 3D |
| `Tab` | Toggle A/B monitoring |

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — System Mermaid diagram, `auralix-scene` JSON spec, plain-language DSP/math notes
- [docs/output_tuning.md](docs/output_tuning.md) — 10-band parametric EQ, combined-peak headroom, AutoEq rules, shared limiter core
- [docs/limitations.md](docs/limitations.md) — Honest limitations (live vs. export HRTF, live keyframes not yet wired, generic KEMAR, separation bleed, battery CPU mode, Kaggle CPU-verified / T4-untested)
- [docs/evaluation.md](docs/evaluation.md) — Measured benchmarks & listening-test template
- [docs/comparison_report.md](docs/comparison_report.md) — Architectural engineering notes

---

## Screenshots

- _Placeholder:_ `docs/screenshots/studio_desktop.png` — Main Studio View (`3D Stage`, `Rotary Knobs`, `Waveform/Spectrum`, `LED Meter`)
- _Placeholder:_ `docs/screenshots/head_tracking.png` — Active MediaPipe Webcam Overlay & `360 Orbit` Preset
- _Placeholder:_ `docs/screenshots/evaluation_view.png` — Blind Randomized A/B Listening Test & Summary Chart

---

## Open Datasets & Licenses

| Component | Source | License |
| :--- | :--- | :--- |
| **MIT KEMAR HRTF** (`mit_kemar_normal_pinna.sofa`) | Bill Gardner & Keith Martin (1994), MIT Media Lab / `sofacoustics.org` | Open academic / free redistribution |
| **Demucs (`htdemucs_6s`)** | Meta Research (`demucs==4.0.1`) | MIT License |
| **PANNs `Cnn14` / AudioSet** | Qiuqiang Kong et al. (Zenodo `3987831`) / Google AudioSet | MIT (code) / CC-BY-4.0 (AudioSet metadata) |
| **PyTorch / torchaudio** | PyTorch Foundation (`2.6.0+cu126`) | BSD-3-Clause |
| **FastAPI / SciPy / NumPy / sofar / librosa / scikit-learn / pyloudnorm / soundfile** | PyPI | MIT / BSD-3 / ISC / LGPL (`libsndfile`) |
| **React / Vite / Three.js / react-three-fiber / Lucide** | npm | MIT |
| **MediaPipe Tasks Vision** | Google (`@mediapipe/tasks-vision`) | Apache-2.0 |
