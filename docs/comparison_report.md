# Spatial Audio Architecture Comparison Report

This document provides an objective engineering comparison between **Auralix**, published spatial audio standards (**ETSI TS 103 190 AC-4 IMS**, **ITU-R BS.2076 ADM**), and open-source spatial audio frameworks (**SPARTA / SAF**, **Resonance Audio**, **Gardner 1995 partitioned convolution**). It is written for final-year engineering evaluation and does **not** claim compatibility with any proprietary commercial format or codec.

---

## 1. System-Level Feature Matrix

| Capability | ETSI TS 103 190 AC-4 (IMS) | ITU-R BS.2076 (ADM BWF) | Open Engines (SPARTA / SAF, Resonance Audio) | **Auralix (Option B)** |
| --- | --- | --- | --- | --- |
| **Primary Purpose** | Broadcast/streaming delivery codec with immersive stereo (IMS) & object rendering | Open archival/interchange container + time-coded metadata (`axml` + PCM) | Real-time DSP plug-ins / SDKs for authored scenes | End-to-end stereo-to-3D AI upmixer + interactive Web/Python renderer |
| **AI Stereo-to-Object Separation** | No (expects pre-authored objects/beds or upstream stems) | No (metadata container only) | No (expects discrete mono/stereo inputs) | **Yes**: 3-stage (`htdemucs_6s` fp16 CUDA → HPSS + NMF soft masks → PANNs `Cnn14` CPU tagging), zero generic residual label |
| **Scene Metadata Format** | Bitstream metadata (proprietary encoder ecosystem) | Open XML (`audioProgramme`, `audioContent`, `audioObject`, `audioBlockFormat`) | Framework-specific parameters / OSC | Open `auralix-scene` JSON + **ITU-R BS.2076-2 ADM XML export** (`GET /api/songs/{id}/scene/adm.xml`) |
| **Beds vs. Discrete Objects** | Channel beds + dynamic objects + divergence | `DirectSpeakers` (`0001`) + `Objects` (`0003`) | Usually object-centric or Ambisonics bus | `kind: "bed"` (`DirectSpeakers`) + `kind: "object"` (`Objects`) + per-object `divergence` |
| **Per-Object Distance Zones** | Rendering presets / near-mid-far-off reverb control | Metadata position/distance | Distance attenuation + room sends | `distance_zone` (`off=0%`, `near=6%`, `mid=18%`, `far=42%` wet send) in Python & live Web Audio |
| **Content-Adaptive Modes** | Presentation profiles (music, dialogue, broadcast) | Programme/content tags | Manual presets | Auto-detected **`music`**, **`film`**, **`podcast`** modes with restrained elevation & dialogue defaults |
| **Dialogue Intelligibility** | Dedicated dialogue enhancement metadata & ducking | Content classification flags | External FX plug-ins | 80 Hz HPF + 2.0–4.2 kHz presence boost (up to +3.2 dB) + RMS sidechain ducker (up to -6 dB) |
| **Convolution Engine** | Proprietary optimized filterbanks | N/A (format spec) | Partitioned FFT / Ambisonics | Offline: DF-EQ MIT KEMAR + **Gardner (1995) non-uniform partitioned FFT** (`base_block=512`). Live: Web Audio `PannerNode` (`HRTF`) + 150 Hz LF bypass |
| **Loudness Management** | Loudness metadata + DRC targeting | Loudness metadata fields | User-managed | Dual mode: **`match`** (original LUFS for blind A/B) or **`headroom`** (`-18 LUFS` + `-1 dBTP` true-peak limiter) |
| **Dynamic Motion / Keyframes** | Frame-accurate object automation | Time-coded `audioBlockFormat` (`rtime`, `duration`) | Host DAW automation | Energy-reactive chorus widening keyframes (`dynamics_auto.py`) exported into ADM XML |
| **Head Tracking** | Consumer device IMU integration | Static/external renderer concern | External OSC / head-tracker input | MediaPipe Face Landmarker (webcam, local WASM) + phone gyroscope via WebSocket + One Euro filter |

---

## 2. Engineering Notes by Subsystem

### 2.1 Diffuse-Field Equalized HRTF & Clarity Preservation
Raw free-field/KEMAR HRIRs exhibit pronounced pinna and ear-canal resonances that can color stereo music when applied uniformly to every instrument. Auralix addresses this with four coupled DSP choices:
1. **Diffuse-field equalization (DF-EQ)** in `auralix/engine/hrtf.py` flattens the average spectral coloration across all 710 MIT KEMAR directions, normalized to unity midband energy (`0 dB`) so bypassed bass and HRTF-filtered mids align seamlessly.
2. **High-shelf restoration (`hrtf.high_shelf_db: 2.0`)** compensates mild upper-register roll-off introduced by nearest-neighbor/IDW interpolation and room damping.
3. **Zero-phase 4th-order Linkwitz-Riley crossover at 150 Hz** (`auralix/engine/clarity.py`) sends sub-bass and kick fundamentals directly to both ears while spatializing only frequencies above 150 Hz.
4. **Dual virtual stereo sources** prevent collapsing genuine stereo stems to mono before HRTF convolution by placing left and right channels at ±half-width angle derived from Mid/Side width.

### 2.2 Gardner (1995) Non-Uniform Partitioned Convolution
Room impulse responses can exceed 20,000–60,000 samples at 44.1 kHz. Rather than running a single monolithic FFT or uniform tiny-block FFTs across the entire tail, `auralix/engine/partitioned_conv.py` implements Gardner's doubling schedule (`1, 1, 2, 2, 4, 4, …`, capped at `8192` samples). Early partitions stay small (`512` samples for room simulation) while late diffuse tail partitions use large FFT blocks to reduce per-sample overhead while matching `scipy.signal.fftconvolve` numerically to `< 1e-9` absolute tolerance.

### 2.3 Content-Adaptive Modes & Headroom Mastering
- **Music**: Restrained elevation limits (avoiding vertical fatigue), `bass` set to `distance_zone="off"`, `vocals` to `"near"`, `strings`/`synth`/`ambience` to `"far"`, `spatial_amount=0.70`, `room.enabled=False` by default, `dynamic_widening=True`.
- **Film**: Dialogue anchored at center (`az=0°`, `el=6°`, `dist=1.45 m`, `"near"`), `dialogue_enhance=0.45`, widened surrounds (`divergence >= 0.22`), `room` enabled (`size=0.62`, `wet_mix=0.16`), `spatial_amount=0.85`.
- **Podcast**: Speech-first intelligibility (`dialogue_enhance=0.80`, `vocals` at `1.2 m`, `"near"`), quiet background bed (`ambience.gain <= 0.35`, music layers `<= 0.65`), tight dry room (`size=0.18`, `damping=0.80`, `wet_mix=0.05`), `dynamic_widening=False`.

### 2.4 Why Option C (Browser AudioWorklet KEMAR Convolver) Was Intentionally Deferred
Option B uses the browser's built-in `PannerNode` (`HRTF`) for live dragging alongside a live `150 Hz` LF bypass split, `2.8 kHz` presence shelf, and per-object distance-zone reverb send, while reserving the Python DF-EQ MIT KEMAR + Gardner room engine for offline WAV export. Running multi-stem 512-tap DF-EQ HRIR convolution inside a custom JavaScript/WASM `AudioWorklet` on every stem would substantially increase CPU load, fan noise, and battery drain on a portable RTX 2050 laptop. This trade-off is transparently labeled in the UI (`Live: Browser HRTF / Export: MIT KEMAR`) and documented in `docs/limitations.md`.

---

## 3. Measured Benchmarks (This Laptop)

Hardware: Windows 11, Python `3.12.2`, `NVIDIA GeForce RTX 2050` (4 GB VRAM).

### 3.1 Core Engine & AI Throughput (`docs/benchmarks.json` + real-track runs)

| Workload | Device | Measured Time | RTF | Equivalent per 1 min audio | Notes |
| --- | --- | --- | --- | --- | --- |
| Binaural render (dry, 10 s 4-stem) | CPU | `0.260 s` | `0.026` | `1.56 s/min` | `38.5×` faster than real time |
| Binaural render (+ room, 10 s 4-stem) | CPU | `0.367 s` | `0.037` | `2.20 s/min` | `27.3×` faster than real time |
| Head-tracking math + One Euro filter | CPU | `18.27 µs / update` | — | — | `10,000`-iteration average |
| `htdemucs` 4-stem separation (10 s) | CUDA | `9.06 s` | `0.906` | `54.4 s/min` | `segment=5 s` |
| `htdemucs` full song (`Ashke.mp3`, `171.46 s`) | CUDA | `33.3 s` | `0.194` | `11.7 s/min` | `5.15×` faster than real time |
| `htdemucs_6s` 30 s preview (`Ashke.mp3`) | CUDA `fp16` | `9.12 s` (Stage 1) | `0.304` | `18.2 s/min` | Peak GPU temp **`59.6 °C`**, SNR **`147.59 dB`** |
| `htdemucs_6s` CPU low-load (`demo_stereo.wav`) | CPU | `7.92 s` (Stage 1) / `13.13 s` total | — | — | Battery-mode fallback, SNR **`146.85 dB`** |

### 3.2 Clarity Pass Measurements (`30 s Ashke.mp3`, `high_shelf_db=1.0` baseline)

| Metric | Original Stereo | Auralix (Before Clarity Pass) | Auralix (After Clarity Pass) | Δ vs Original (After) |
| --- | --- | --- | --- | --- |
| Integrated LUFS | `-8.51` | `-8.76` | `-9.13` | `-0.62 LU` |
| True Peak (`dBTP`) | `-1.00` | `-1.00` | `-1.00` | `0.00 dB` |
| Spectral Centroid (Hz) | `3734` | `2897` | `2847` | `-887 Hz` |
| Low Band (`20–250 Hz`, dB rel) | `42.09` | `25.25` (`-16.84`) | `41.93` | **`-0.16 dB`** |
| Mid Band (`250–4 kHz`, dB rel) | `21.87` | `24.87` (`+3.00`) | `20.06` | `-1.81 dB` |
| High Band (`4 kHz–Nyq`, dB rel) | `6.69` | `1.10` (`-5.59`) | `3.81` | `-2.88 dB` |
| Air Band (`4–16 kHz`, dB rel) | `8.44` | `2.87` (`-5.57`) | `5.57` | `-2.87 dB` |

*Note:* Option B raises `hrtf.high_shelf_db` from `1.0` to `2.0` to lift the remaining `-2.87 dB` air-band delta toward neutral while keeping natural tonal balance. Restoring `+16.68 dB` of sub-bass energy via the 150 Hz LR4 bypass mathematically shifts the overall energy-weighted spectral centroid downward slightly even though the High and Air bands improved by `+2.7 dB`.

---

## 4. Honest Limitations

1. **Non-personalized HRTF**: Uses the generic MIT KEMAR normal-pinna dataset rather than individual listener anthropometric scans; front/back reversals and elevation accuracy vary per listener.
2. **Headphone-only accuracy**: Binaural rendering assumes isolated stereo headphone playback and is not designed for loudspeaker listening without crosstalk cancellation.
3. **Live vs. offline HRTF mismatch**: Live interaction uses the browser's `PannerNode` (`HRTF`), while offline export uses DF-EQ MIT KEMAR (`mit_kemar_normal_pinna.sofa`), so minor timbral differences can exist between real-time preview and exported WAV.
4. **Source separation artifacts & bleed**: `htdemucs_6s` guitar and piano stems are weaker than vocals/drums/bass; soft-masked NMF residual splitting preserves near-perfect algebraic reconstruction (`~147 dB` SNR) but cannot guarantee zero perceptual bleed between instruments.
5. **Offline keyframe trajectory rendering**: Energy-reactive chorus keyframes are generated and exported accurately to ADM XML (`audioBlockFormat`), while the Python sample renderer currently evaluates static object positions during convolution (block-rate trajectory interpolation is future work).
6. **Hardware/codec scope**: Auralix does not implement AC-4 perceptual bitstream entropy coding, proprietary commercial metadata/encoders, or hardware AVR transport.
