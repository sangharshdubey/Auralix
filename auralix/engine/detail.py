"""Gentle 3-band upward compression ("Detail", 0–100%) matching the browser AudioWorklet.

Single source of truth mirrored identically in ``web/public/worklets/detailProcessorCore.js``:
  1. Causal 3-band 4th-order Linkwitz-Riley (LR4) crossover at 250 Hz and 3500 Hz
     with a matched 2nd-order all-pass filter on the Low band so Low + Mid + High
     sums flat (0 dB ripple) with zero comb filtering.
  2. Low band (< 250 Hz) receives **0.0 dB boost** (bass stays solid and centered).
  3. Mid (250–3500 Hz) and High (> 3500 Hz) bands receive gentle soft-gated upward
     compression ONLY between the noise gate floor and upper threshold:
       - Below ``gate_db - 6 dB``: 0 dB boost (silence, hiss, stem artefacts untouched).
       - Above upper threshold (loud hits): 0 dB boost.
       - Transient crest guard (``|x| / (env + 1e-6) > 3.5``) ducks boost to 0 dB so
         drum snaps and vocal plosives stay uncolored.
  4. High-passed, gated Mid/Side side-channel lift (up to +2.0 dB on Mid + High only):
     centered lead vocals (L == R) and bass stay dead-center.
  5. **NO separate loudness matcher here** — one single loudness-matching stage runs
     for the entire chain inside ``output_tuning.py`` / ``webAudioEngine.ts``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt

LOW_CROSSOVER_HZ = 250.0
HIGH_CROSSOVER_HZ = 3500.0
MID_THRESHOLD_DB = -18.0
HIGH_THRESHOLD_DB = -22.0
MID_MAX_BOOST_DB = 4.5
HIGH_MAX_BOOST_DB = 5.5
GATE_KNEE_DB = 6.0
CREST_GUARD_START = 2.8
CREST_GUARD_FULL = 4.8
MAX_SIDE_BOOST_DB = 2.0


def _matched_allpass_sos(freq_hz: float, sample_rate: float) -> np.ndarray:
    """2nd-order Butterworth-matched all-pass at ``freq_hz`` (Q=0.7071).

    For an LR4 crossover split (two cascaded 2nd-order Butterworths), the LP+HP
    sum is itself a 2nd-order all-pass with Q = 1/sqrt(2) = 0.7071. Passing the
    Low band through this all-pass matches its phase to (Mid + High) identically.
    """
    wc = max(1e-4, min(0.95, float(freq_hz) / (0.5 * float(sample_rate))))
    w0 = math.pi * wc
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * 0.7071067811865476)
    a0 = 1.0 + alpha
    b0 = (1.0 - alpha) / a0
    b1 = (-2.0 * cos_w0) / a0
    b2 = (1.0 + alpha) / a0
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0
    return np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)


def split_3band_lr4(
    stereo: np.ndarray,
    sample_rate: float,
    low_hz: float = LOW_CROSSOVER_HZ,
    high_hz: float = HIGH_CROSSOVER_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal 3-band LR4 crossover with matched all-pass on Low band (flat sum)."""
    arr = np.asarray(stereo, dtype=np.float64)
    nyq = 0.5 * float(sample_rate)
    wc_lo = max(1e-4, min(0.90, float(low_hz) / nyq))
    wc_hi = max(wc_lo + 1e-3, min(0.95, float(high_hz) / nyq))

    bw_lo_lp = butter(2, wc_lo, btype="lowpass", output="sos")
    bw_lo_hp = butter(2, wc_lo, btype="highpass", output="sos")
    bw_hi_lp = butter(2, wc_hi, btype="lowpass", output="sos")
    bw_hi_hp = butter(2, wc_hi, btype="highpass", output="sos")
    ap_hi = _matched_allpass_sos(high_hz, sample_rate)

    # LR4 = cascade two 2nd-order Butterworth sections (axis=0)
    low_raw = sosfilt(bw_lo_lp, sosfilt(bw_lo_lp, arr, axis=0), axis=0)
    upper = sosfilt(bw_lo_hp, sosfilt(bw_lo_hp, arr, axis=0), axis=0)

    # Align Low band phase with (Mid + High)
    low = sosfilt(ap_hi, low_raw, axis=0)
    # Standard LR4 crossover polarity: Mid is inverted when summing LP2+HP2 -> HP+LP stays all-pass
    mid = sosfilt(bw_hi_lp, sosfilt(bw_hi_lp, upper, axis=0), axis=0)
    high = sosfilt(bw_hi_hp, sosfilt(bw_hi_hp, upper, axis=0), axis=0)
    return low, mid, high


def _upward_compress_band(
    band: np.ndarray,
    sample_rate: float,
    detail: float,
    threshold_db: float,
    max_boost_db: float,
    gate_db: float,
    side_boost_enabled: bool,
) -> tuple[np.ndarray, float]:
    """Apply soft-gated upward compression + transient crest guard + optional M/S side lift."""
    n = band.shape[0]
    if n == 0 or detail <= 1e-5:
        return band.copy(), 0.0

    sr = float(sample_rate)
    atk_c = math.exp(-1.0 / max(1.0, 0.015 * sr))
    rel_c = math.exp(-1.0 / max(1.0, 0.140 * sr))
    ratio = 1.0 + 0.65 * detail
    slope = 1.0 - 1.0 / ratio
    band_max_boost = max_boost_db * detail
    gate_lo = gate_db - GATE_KNEE_DB

    # Linked stereo magnitude envelope (preserves stereo image!)
    abs_stereo = np.max(np.abs(band), axis=1).tolist()
    gains = np.ones(n, dtype=np.float64)
    side_gains = np.ones(n, dtype=np.float64)

    env = 0.0
    max_lift_db = 0.0
    side_max_db = MAX_SIDE_BOOST_DB * detail if side_boost_enabled else 0.0

    for i in range(n):
        x_abs = abs_stereo[i]
        if x_abs > env:
            env = atk_c * env + (1.0 - atk_c) * x_abs
        else:
            env = rel_c * env + (1.0 - rel_c) * x_abs

        env_db = -180.0 if env <= 1e-9 else 20.0 * math.log10(env)

        # Smooth soft-knee noise gate (0 below gate_db - 6, 1 above gate_db)
        if env_db <= gate_lo:
            gate_w = 0.0
        elif env_db >= gate_db:
            gate_w = 1.0
        else:
            t_g = (env_db - gate_lo) / GATE_KNEE_DB
            gate_w = t_g * t_g * (3.0 - 2.0 * t_g)  # smoothstep

        # Transient crest guard: duck boost on sharp drum/consonant spikes
        crest = x_abs / (env + 1e-6)
        if crest <= CREST_GUARD_START:
            crest_w = 1.0
        elif crest >= CREST_GUARD_FULL:
            crest_w = 0.0
        else:
            crest_w = 1.0 - (crest - CREST_GUARD_START) / (CREST_GUARD_FULL - CREST_GUARD_START)

        if env_db < threshold_db and gate_w > 0.0 and crest_w > 0.0:
            raw_db = (threshold_db - env_db) * slope
            lift_db = min(band_max_boost, raw_db) * gate_w * crest_w
        else:
            lift_db = 0.0

        if lift_db > max_lift_db:
            max_lift_db = lift_db
        gains[i] = 10.0 ** (lift_db / 20.0)

        if side_max_db > 0.0 and gate_w > 0.0:
            s_db = side_max_db * gate_w * crest_w
            side_gains[i] = 10.0 ** (s_db / 20.0)

    out = band * gains[:, None]

    # Gentle high-passed (>250 Hz), gated Mid/Side side-channel boost
    if side_max_db > 0.0:
        mid = 0.5 * (out[:, 0] + out[:, 1])
        side = 0.5 * (out[:, 0] - out[:, 1]) * side_gains
        out = np.stack([mid + side, mid - side], axis=1)

    return out, max_lift_db


def apply_detail_processor(
    stereo: np.ndarray,
    sample_rate: float,
    *,
    amount: float = 0.0,
    enabled: bool = True,
    gate_threshold_db: float = -52.0,
    side_boost_enabled: bool = True,
) -> tuple[np.ndarray, float]:
    """Apply gentle 3-band Detail processing (returns ``(processed_stereo, peak_lift_db)``).

    When ``enabled`` is False or ``amount <= 0``, returns a bit-exact copy.
    Contains **NO** internal loudness matcher — the single master loudness stage
    runs once for the whole chain in ``output_tuning.py``.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    detail = max(0.0, min(1.0, float(amount) / 100.0))
    if arr.size == 0 or not enabled or detail <= 1e-5:
        return arr.copy(), 0.0
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)

    low, mid, high = split_3band_lr4(arr, sample_rate)

    mid_out, mid_lift = _upward_compress_band(
        mid,
        sample_rate,
        detail,
        MID_THRESHOLD_DB,
        MID_MAX_BOOST_DB,
        gate_threshold_db,
        side_boost_enabled,
    )
    high_out, high_lift = _upward_compress_band(
        high,
        sample_rate,
        detail,
        HIGH_THRESHOLD_DB,
        HIGH_MAX_BOOST_DB,
        gate_threshold_db - 4.0,
        side_boost_enabled,
    )

    recombined = low + mid_out + high_out
    return recombined.astype(np.float64), round(max(mid_lift, high_lift), 3)
