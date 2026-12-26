# Auralix — Evaluation & Performance Report Template

This document combines measured objective benchmarks from `scripts/benchmark.py` (`docs/benchmarks.json`) with a structured template for subjective blind A/B listening-test results exported from `data/eval/results.csv`.

---

## 1. Test Environment

- **OS:** Windows (`python 3.12.2`)
- **GPU:** `NVIDIA GeForce RTX 2050` (4 GB VRAM, `torch==2.6.0+cu126`)
- **HRTF Dataset:** `mit_kemar_normal_pinna.sofa` (710 positions, 512 taps, 44,100 Hz)
- **AI Model:** Demucs `htdemucs` (`segment=5s`, `overlap=0.25`, `shifts=1`)
- **DSP Settings:** `sample_rate=44100 Hz`, `block_size=2048`, `interpolation="idw"` (`k=4`)

---

## 2. Measured Objective Performance (`10 s` 4-Stem Clip)

| Pipeline Stage | Hardware | Elapsed (`10 s` clip) | Real-Time Factor (RTF) | Time per Minute of Audio | Speedup vs Real Time |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Dry 4-stem binaural render** (MIT KEMAR FFT) | CPU | `0.260 s` | `0.0260` | `1.56 s / min` | **38.5× faster** |
| **4-stem binaural + room simulation** | CPU | `0.367 s` | `0.0367` | `2.20 s / min` | **27.2× faster** |
| **Demucs `htdemucs` 4-stem separation** | CUDA (RTX 2050) | `9.06 s` | `0.906` | `54.4 s / min` | **1.10× faster** |
| **Head-tracking rotation + One Euro filter** | CPU | `18.27 µs / update` | — | — | `0.0183 ms` compute |

> **Latency note:** In live browser testing with headless MediaPipe Face Landmarker (`XNNPACK CPU` delegate), per-frame landmark detection measured **~14 ms**; combined with camera capture (~33 ms at 30 fps) and One Euro smoothing, end-to-end motion-to-sound latency is typically **50–90 ms**. Live Web Audio output latency depends on the host audio driver (`baseLatency + outputLatency`, displayed in the top bar as `LAT`).

Re-run benchmarks anytime with:
```powershell
.\.venv\Scripts\python.exe scripts/benchmark.py
```

---

## 3. Acoustic Verification Summary

Measured from automated `pytest` checks and `scripts/generate_sweep_test.py` (`data/samples/left_front_right_test.wav`):

| Test Position | Left Ear RMS | Right Ear RMS | Level Difference | Result |
| :--- | ---: | ---: | ---: | :--- |
| **Left (`+90°`, `-X`)** | `0.0863` | `0.0355` | `+7.7 dB` Left | Pass |
| **Front (`0°`, `-Z`)** | `0.0533` | `0.0549` | `0.26 dB` (near-equal) | Pass |
| **Right (`-90°`, `+X`)** | `0.0328` | `0.0815` | `+7.9 dB` Right | Pass |

---

## 4. Subjective Blind A/B Listening-Test Template

Use the **Eval** tab in Auralix (`Studio / Eval` toggle) with closed-back or open-back **headphones** to run randomized blind trials (`Clip X` vs `Clip Y`, where Original Stereo vs Auralix 3D is randomized per trial). Export results via **CSV** (`data/eval/results.csv`).

### Recommended Protocol
- **Participants:** `N = ___` listeners (normal self-reported hearing, headphones required)
- **Tracks:** 3–4 short excerpts (20–30 s) spanning genres (e.g., vocal pop, acoustic, rock/drums, electronic)
- **Scale:** 1 (Poor) to 5 (Excellent) for **Immersion**, **Clarity**, and **Naturalness**

### Results Table (Fill from `data/eval/results.csv`)

| Track | Trials ($n$) | Preferred Auralix 3D (%) | Preferred Original (%) | Tie (%) | Mean Immersion (1–5) | Mean Clarity (1–5) | Mean Naturalness (1–5) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| _Track 1_ | ___ | ___% | ___% | ___% | ___ | ___ | ___ |
| _Track 2_ | ___ | ___% | ___% | ___% | ___ | ___ | ___ |
| _Track 3_ | ___ | ___% | ___% | ___% | ___ | ___ | ___ |
| **Overall** | ___ | ___% | ___% | ___% | ___ | ___ | ___ |

### Key Observations (Fill After Trials)
- Where did listeners consistently prefer Auralix 3D?
- Were any front-back reversals or separation artifacts reported?
- Did live head tracking help externalize the sound image?
