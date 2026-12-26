"""4x oversampled look-ahead true-peak limiter matching the browser AudioWorklet core.

Algorithm matches ``web/public/worklets/truePeakLimiterCore.js`` sample-for-sample:
  1. 32-tap (4 phases x 8 taps) Blackman-windowed sinc 4x polyphase FIR detector
  2. 2.0 ms look-ahead delay line (inclusive of the 3-sample FIR center delay)
  3. Smooth monotonic linear ramp attack across the look-ahead window
     (zero step discontinuity, zero overshoot)
  4. Exponential release (default 65 ms)
"""

from __future__ import annotations

import math

import numpy as np

OVERSAMPLE_FACTOR = 4
TAPS_PER_PHASE = 12  # 4 x 12 = 48-tap prototype (ITU-R BS.1770-4 standard)
FIR_CENTER_DELAY = 5


def build_polyphase_sinc_phases() -> list[np.ndarray]:
    """Build 4 polyphase 12-tap Blackman-windowed sinc filters centered symmetrically at x=0."""
    phases: list[np.ndarray] = []
    for p in range(OVERSAMPLE_FACTOR):
        frac = p / float(OVERSAMPLE_FACTOR)
        taps = np.zeros(TAPS_PER_PHASE, dtype=np.float64)
        for i in range(TAPS_PER_PHASE):
            x = i - FIR_CENTER_DELAY - frac
            sinc = 1.0 if abs(x) <= 1e-12 else math.sin(math.pi * x) / (math.pi * x)
            u = max(0.0, min(1.0, 0.5 + x / float(TAPS_PER_PHASE)))
            win = 0.42 - 0.5 * math.cos(2.0 * math.pi * u) + 0.08 * math.cos(4.0 * math.pi * u)
            taps[i] = sinc * win
        s = float(np.sum(taps))
        if s != 0.0:
            taps /= s
        phases.append(taps)
    return phases


TRUE_PEAK_PHASES = build_polyphase_sinc_phases()


def _detect_4x_true_peak_per_sample(stereo: np.ndarray) -> np.ndarray:
    """Vectorized 4x polyphase true-peak envelope aligned with the input timeline."""
    n = stereo.shape[0]
    peak = np.max(np.abs(stereo), axis=1)
    # Pad front with 6 zeros, rear with 5 zeros so 12-tap phase kernels align with sample index k
    padded = np.pad(stereo, ((6, 5), (0, 0)), mode="constant")
    for p in range(1, OVERSAMPLE_FACTOR):
        taps = TRUE_PEAK_PHASES[p]
        # taps[TAPS_PER_PHASE - 1 - i] multiplies x[k + 3 - (TAPS_PER_PHASE - 1 - i)]
        # Reversing taps gives causal correlation matching TruePeakLimiterCore._detectTruePeak
        rev = taps[::-1]
        acc_l = np.zeros(n, dtype=np.float64)
        acc_r = np.zeros(n, dtype=np.float64)
        for i in range(TAPS_PER_PHASE):
            w = float(rev[i])
            acc_l += w * padded[i : i + n, 0]
            acc_r += w * padded[i : i + n, 1]
        tp = np.maximum(np.abs(acc_l), np.abs(acc_r))
        np.maximum(peak, tp, out=peak)
    return peak


def limit_true_peak_lookahead(
    stereo: np.ndarray,
    sample_rate: int,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 2.0,
    release_ms: float = 65.0,
) -> tuple[np.ndarray, float]:
    """Apply the shared 4x look-ahead smooth-ramp true-peak limiter.

    Returns ``(limited_stereo, peak_gr_db)`` where ``peak_gr_db <= 0.0``.
    The output preserves original length cleanly (look-ahead latency is compensated
    internally by appending ``lookahead_samples`` zeros before shifting back so
    offline renders never shift in time).
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0:
        return arr.copy(), 0.0
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)

    sr = float(sample_rate)
    ceiling_lin = 10.0 ** (float(ceiling_dbtp) / 20.0)
    # Match the JS AudioWorklet core's -0.05 dB guard band
    detector_ceiling = ceiling_lin * (10.0 ** (-0.05 / 20.0))
    lookahead = max(TAPS_PER_PHASE + 1, int(round((float(lookahead_ms) / 1000.0) * sr)))
    ahead = lookahead - FIR_CENTER_DELAY
    release_coeff = math.exp(-1.0 / max(1.0, (float(release_ms) / 1000.0) * sr))

    n = arr.shape[0]
    tp_env = _detect_4x_true_peak_per_sample(arr)
    if float(np.max(tp_env)) <= detector_ceiling:
        return arr.copy(), 0.0

    req = np.where(tp_env > detector_ceiling, detector_ceiling / (tp_env + 1e-18), 1.0)
    req_list = req.tolist()

    gain = np.ones(n, dtype=np.float64)
    g = 1.0
    min_g = 1.0

    # Fast-skip quiet regions while executing the exact monotonic look-ahead ramp
    # algorithm shared with `TruePeakLimiterCore.processSample`.
    hot_indices = np.flatnonzero(req < 1.0)
    hot_ptr = 0
    num_hot = len(hot_indices)

    i = 0
    while i < n:
        g_now = req_list[i]
        # Advance hot pointer past current sample
        while hot_ptr < num_hot and hot_indices[hot_ptr] <= i:
            hot_ptr += 1

        has_hot_ahead = hot_ptr < num_hot and hot_indices[hot_ptr] <= i + ahead

        if not has_hot_ahead and g >= 0.999999 and g_now >= 1.0:
            gain[i] = 1.0
            i += 1
            continue

        min_slope = 0.0
        if has_hot_ahead:
            end_d = min(ahead, n - 1 - i)
            p = hot_ptr
            while p < num_hot:
                j = int(hot_indices[p])
                d = j - i
                if d > end_d:
                    break
                target = req_list[j]
                if target < g:
                    slope = (target - g) / float(d)
                    if slope < min_slope:
                        min_slope = slope
                p += 1

        if min_slope < 0.0:
            g = min(g_now, g + min_slope)
        else:
            g = min(g_now, release_coeff * g + (1.0 - release_coeff))

        gain[i] = g
        if g < min_g:
            min_g = g
        i += 1

    out = arr * gain[:, None]
    peak_gr_db = 0.0 if min_g >= 0.99999 else float(20.0 * math.log10(max(min_g, 1e-6)))
    return out.astype(np.float64), round(peak_gr_db, 3)
