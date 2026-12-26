# Output Tuning — Plain-Language Engineering & Viva Guide

This document explains how Auralix's **Output Tuning** system works in simple language so you can answer technical viva questions clearly and accurately.

---

## 1. Why do Headphones, Earbuds, and Speakers need different processing?
- **Headphones & Earbuds** seal or hover directly over each ear, so your left ear hears *only* the left channel and your right ear hears *only* the right channel. That means **HRTF (Head-Related Transfer Function)** filtering works cleanly to create 3D cues around and behind your head.
- **Speakers** play into an open room where both ears hear *both* speakers (acoustic crosstalk). Running HRTF on loudspeakers causes hollow comb filtering and kills clarity. Therefore, Auralix **skips HRTF completely** in `Speakers` mode and uses **equal-power stereo panning with inverse-distance volume** (`1 / d`) instead.
- **Built-in presets are starting points, not calibrated measurements:** Every headphone/earbud model has a different frequency response. Built-in curves are honestly labeled *Starting Point*; for real calibration, users can import measured **AutoEq ParametricEQ `.txt`** profiles.

---

## 2. Why a 10–16 band Parametric EQ using RBJ Biquads?
A graphic EQ only lets you boost or cut fixed sliders. A **parametric EQ** lets you control three parameters per band:
- **Frequency (`Hz`):** Where on the spectrum to act (`20 Hz`–`20 kHz`).
- **Gain (`dB`):** How much to boost or cut (`-18` to `+18 dB`).
- **Q (Quality Factor):** How wide or narrow the bell curve is (`0.2` wide → `10.0` surgical).

Both Python (`auralix/engine/eq_math.py`) and the browser (`BiquadFilterNode` + `web/src/audio/outputTuning.ts`) use the exact same **Robert Bristow-Johnson (RBJ) Audio EQ Cookbook** second-order filter formulas, so live playback and offline WAV export match mathematically (`±0.05 dB`).

---

## 3. Why compute headroom from the *combined* EQ peak (and not just the biggest band)?
If you boost **125 Hz by `+6 dB`** and **250 Hz by `+6 dB`** with wide `Q = 0.6`, the two bells overlap and *add together* in the region between them — creating a **>+7.5 dB combined peak**, not `+6 dB`!

If we only turned the volume down by `-6 dB`, the overlapping region would still clip. Instead, Auralix evaluates the **product of all enabled filters** across **512 log-spaced frequencies** (`20 Hz`–`20 kHz`) and trims the input by the exact combined peak:
- `auto_trim_db = min(0, -max_combined_peak_dB)`
- **Non-stacking AutoEq rule:** When an AutoEq file already supplies `Preamp: -6.2 dB`, we do **not** add both trims together (which would make the track way too quiet). We pick the safer single value: `min(auto_trim_db, min(0, autoeq_preamp_db))`.

---

## 4. Why switch presets without clicks or restarts?
Inside `WebAudioSpatialEngine`, **both** branches (HRTF for Headphones/Earbuds and Stereo Pan for Speakers) stay connected permanently in parallel. Switching presets never stops or recreates `AudioBufferSourceNode`s. Instead, two `GainNode`s smoothly crossfade over ~60 ms (`setTargetAtTime(..., now, 0.02)`), eliminating clicks and pops.

The master EQ also pre-allocates **16 biquad slots**, so switching from a 10-band preset to a 14-band AutoEq profile never rewires the audio graph mid-song.

---

## 5. How do stereo stems stay wide in *both* HRTF and Speakers?
If you collapsed a wide stereo guitar or synth to mono before placing it in 3D, the song would suddenly feel narrow and flat. Both Python and the browser run the exact same Mid/Side width check:
- **Mono or narrow (`width <= 0.03`):** 1 centered virtual source at the object's azimuth.
- **Wide stereo (`width > 0.03`):** Splits Left and Right channels into **two virtual sources** placed at `azimuth ± half_width_deg` (`half_width_deg = min(38°, 10° + width × 56°)`), each at `0.5×` gain.

In `Speakers` mode, each virtual source uses the **equal-power stereo pan law**:
- `pan = clamp(-sin(azimuth), -1, +1)` (`+90°` left → `-1`, `0°` front → `0`, `-90°` right → `+1`)
- `gain_L = cos((pan + 1) × π/4)`, `gain_R = sin((pan + 1) × π/4)`
This keeps perceived loudness constant as a sound pans from left through center to right.

---

## 6. Why an `AudioWorklet` Look-Ahead True-Peak Limiter instead of `DynamicsCompressorNode`?
1. **`DynamicsCompressorNode` is NOT a true-peak limiter:** It only reacts to sample levels (missing **inter-sample peaks** that occur when a digital-to-analog converter reconstructs the smooth analog wave between two samples — up to `+3 dB` higher on a worst-case `fs/4` wave!).
2. **Auralix's shared limiter (`truePeakLimiterCore.js` / `true_peak_limiter.py`):**
   - Uses a **4×12 (48-tap) symmetrically centered Blackman-windowed sinc FIR** (ITU-R BS.1770-4 standard) to predict true inter-sample peaks with `< 0.01 dB` error at `fs/4`.
   - Delays the audio by **2.0 ms** (`look-ahead`), giving the limiter time to ramp gain down *smoothly* before the transient hits — **zero overshoot, no flat clipping distortion**.
   - Releases smoothly over **65 ms** after the peak passes.
   - **Verified independently:** Both Python and Vitest tests check the limiter output using a *separate* **8× Kaiser/64-tap oversampling meter**, never validating the limiter with its own detector.
   - **No double limiting:** `BinauralRenderer` is called with `normalize_output=False, loudness_match=False`, so one single master chain runs:
     `EQ + Combined Headroom → Measure LUFS → Match Trim → Final True-Peak Limiter`.

---

## 7. Why Loudness-Matched (LUFS) A/B Comparison?
Human hearing automatically perceives louder audio as "better", clearer, and fuller — even if it is identical. Measuring **ITU-R BS.1770-4 integrated LUFS** (which applies K-weighting to approximate human ear sensitivity, plus 400 ms gating blocks) lets Auralix match the level between `A · Original Stereo` and `B · Auralix 3D` (and **after** EQ + headroom in offline export) so comparisons judge *real* spatial quality, not volume differences.

---

## 8. Likely Viva Questions & Crisp Answers
- **Q: Did you rewrite the original binaural renderer?**
  No. `BinauralRenderer` (`auralix/engine/renderer.py`) is untouched. `output_tuning.py` wraps it with `normalize_output=False, loudness_match=False` to prevent double processing and routes `Speakers` to a separate stereo-pan renderer.
- **Q: Why does a live web preset still differ slightly from the exported WAV on Headphones?**
  Live playback uses the browser's built-in `PannerNode` (`HRTF`), while offline WAV export uses DF-EQ **MIT KEMAR** SOFA filters. Stereo splitting angles, EQ biquads, headroom, LUFS matching, and the look-ahead true-peak limiter match mathematically (`±0.05 dB` EQ, `±0.25 dB` GR, `±0.20 LU`).
- **Q: What happens if a user enables `Export EQ: OFF`?**
  The exported WAV skips the 10–16 band output EQ (useful if you run external headphone calibration software) while still honoring the selected output path (`HRTF` vs. `Stereo Pan`) and `-1.0 dBTP` true-peak limiter.
