# Auralix — Known Limitations

This document records the honest technical limitations of Auralix so they can be reported accurately in evaluation and viva documentation.

## 1. Live Playback vs. Offline Export HRTF Difference
- **Live browser playback** uses the **Web Audio API's built-in `PannerNode` (`panningModel = 'HRTF'`)**, which relies on each browser's internal HRTF dataset and panning implementation. This keeps interactive dragging and head tracking responsive at low latency.
- **Offline rendering and WAV export** (CLI and Python backend) use the custom block-based FFT renderer convolved with the **MIT KEMAR** SOFA dataset (`mit_kemar_normal_pinna.sofa`).
- Because the two paths use different HRTF filter sets (and slightly different distance/reverb processing), **live playback and offline export will sound slightly different** — particularly in vertical elevation cues, timbre, and subtle front/back localization.
- The UI intentionally labels the active paths honestly (`Live: Browser HRTF / Export: MIT KEMAR`) rather than claiming both use KEMAR.
- **Live playback does not yet play back `obj.keyframes`.** Interactive sphere dragging and `360° Auto-Orbit` move live in the browser, while **offline WAV export** (both HRTF `headphones`/`earbuds` and non-HRTF `speakers`) renders `obj.keyframes` using shortest-arc spherical interpolation (`dynamic_renderer.py`). Exact `180°` opposite moves follow the **front arc** (`0°`), and ADM XML export inserts an explicit front midpoint keyframe so third-party ADM renderers follow the same path.

## 2. Non-Personalized (Generic) HRTF
- MIT KEMAR is measured on a standardized acoustic mannequin rather than an individual listener's head and pinnae (outer ears).
- Generic HRTFs can cause front-back confusion, elevated phantom images, or weaker vertical cues for listeners whose ear geometry differs significantly from KEMAR.

## 3. Headphone-Only Accuracy
- Binaural rendering assumes left and right ear signals arrive independently with minimal acoustic crosstalk.
- Playing binaural output through loudspeakers causes left-ear audio to reach the right ear (and vice versa), collapsing the 3D spatial image.

## 4. AI 3-Stage Source Separation & Labeling Artifacts (Phase 2)
- Stage 1 (`htdemucs_6s`) separates `vocals`, `drums`, `bass`, `guitar`, and `piano`, but the **piano and guitar stems are noticeably weaker** than vocals, drums, and bass — they can be quieter, bleed into each other, or occasionally sound muffled on dense mixes.
- Stage 2 splits the exact residual (`original - sum(stage1)`) with `librosa` HPSS and NMF soft masks. A **small `Ambience` residual always exists** to hold leftover atmospheric energy and preserve exact additive reconstruction SNR without inventing a generic catch-all stem.
- Stage 3 **instrument labels are probabilities** from PANNs `Cnn14` (AudioSet) — complex layered sounds can receive low-confidence or imperfect labels, in which case Auralix applies a safe descriptive acoustic fallback (e.g., `"Mid synth layer"` or `"High percussion layer"`).
- **Bleed between instruments is possible** (e.g., reverb tails, hi-hats leaking into vocals, or synth chords leaking into guitar/piano). Placing stems with bleed far apart in 3D space can subtly pull background energy toward another object's direction.

## 5. Processing Time, Battery Mode & Latency Limits
- Offline Demucs separation is not instantaneous; long songs take noticeable processing time (a 30-second preview mode is provided for quick iteration).
- When unplugged on **battery** (or when no CUDA GPU is available), Auralix automatically switches to **CPU mode with capped thread count** to keep laptop heat, fan noise, and battery drain low. Separation settings (`segment_seconds`, `overlap`, `shifts`, and `residual_groups`) remain **identical** to CUDA mode so outputs stay consistent across devices; only `device`, `fp16`, and CPU thread count change. CPU separation is therefore slower than plugged-in CUDA `fp16` mode.
- Webcam head tracking runs at camera frame rate (typically 30 fps), introducing a small motion-to-sound latency combined with One Euro filter smoothing.
- On mobile devices, browser gyroscope access (`DeviceOrientationEvent`) requires **HTTPS** (or `localhost`), so plain LAN `http://` connections may be blocked by mobile browsers.

## 6. Cloud Mode (Kaggle) Verification Status (Phase 1)
- **Kaggle CPU parity is verified end to end.** On a 30-second preview of `Ashke.mp3` with matched settings (`htdemucs_6s`, `segment_seconds=5`, `overlap=0.10`, `shifts=0`, `residual_groups=3`), all 7 stems downloaded with passing SHA-256 checksums (`result_manifest.json`, `reconstruction_snr_db=147.59 dB`) and matched local CPU `fp32` at **`80.91–127.66 dB` SNR** (`MaxDiff ≤ 0.000005`, `ΔRMS 0.00 dB`) despite Kaggle running `torch 2.11.0+cpu` vs. local `torch 2.6.0`. Matched comparison against local CUDA `fp16` showed only expected `fp32` vs. `fp16` precision differences (`bass 64.23 dB`, `drums 57.45 dB`, `vocals 58.41 dB` SNR; `-70 dBFS` `ambience` floor at `11.33 dB` SNR).
- **Kaggle T4 GPU execution is currently untested.** The initial T4 GPU kernel (`sangharshdubey/auralix-split-fa392b1aa5057d0c`) remained queued past timeout and was stopped manually, so only Kaggle **CPU** execution is verified end to end until a live T4 GPU run completes when Kaggle's GPU queue allows.
- **Cloud Mode Phase 2 (Cloud Export) has not been started.**
