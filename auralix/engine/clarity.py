"""Clarity Pass DSP utilities: LR4 crossover, LUFS loudness matching, true-peak limiting, and metrics.

All steps include plain-language explanations of the math so the code doubles
as clear project documentation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pyloudnorm as pyln
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt


@dataclass(frozen=True)
class ClarityMetrics:
    """Objective spectral & loudness measurements for one stereo audio clip."""

    lufs: float
    true_peak_dbtp: float
    spectral_centroid_hz: float
    low_db: float        # 20 - 250 Hz
    mid_db: float        # 250 - 4000 Hz
    high_db: float       # 4000 - Nyquist
    air_db: float        # 4000 - 16000 Hz

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def linkwitz_riley_crossover(
    stereo: np.ndarray,
    sample_rate: int,
    crossover_hz: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split stereo audio into low and high bands using a zero-phase 4th-order Linkwitz-Riley crossover.

    Math in plain language:
        Passing a signal forward AND backward (``sosfiltfilt``) through a
        2nd-order Butterworth filter squares its magnitude response and cancels
        its phase shift completely:
            |H_LP(f)|^2 + |H_HP(f)|^2 = 1.0  at every frequency f
        At the crossover frequency ``f_c`` (e.g. 150 Hz), both bands sit at
        -6 dB and add back together cleanly to 0 dB with zero comb filtering.
        Keeping frequencies below 150 Hz out of the HRTF preserves tight, punchy
        kick drums and bass fundamentals while everything above 150 Hz gets full
        3D binaural localization.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0 or crossover_hz <= 0.0:
        return np.zeros_like(arr), arr.copy()

    nyquist = 0.5 * float(sample_rate)
    wc = max(1e-4, min(0.95, float(crossover_hz) / nyquist))
    if len(arr) < 32:
        return np.zeros_like(arr), arr.copy()

    sos_lp = butter(2, wc, btype="lowpass", output="sos")
    padlen = min(3 * (2 * len(sos_lp) + 1), len(arr) - 1)
    low = sosfiltfilt(sos_lp, arr, axis=0, padlen=padlen)
    # Complementary zero-phase Linkwitz-Riley 4th-order split:
    # At crossover_hz, |H_LP|^2 = 0.5 (-6 dB), so high = x - low is also 0.5 (-6 dB)
    # and low + high reconstructs x exactly at every frequency and every sample.
    high = arr - low
    return low.astype(np.float64), high.astype(np.float64)


def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Measure integrated loudness in LUFS (ITU-R BS.1770-4 via pyloudnorm)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -70.0
    if arr.ndim == 1:
        arr = arr[:, None]
    # BS.1770-4 gating block is 400 ms; fall back to RMS dBFS for ultra-short clips
    if arr.shape[0] < int(0.45 * sample_rate):
        rms = float(np.sqrt(np.mean(arr * arr)))
        return -70.0 if rms <= 1e-12 else float(20.0 * np.log10(rms))

    meter = pyln.Meter(int(sample_rate))
    lufs = float(meter.integrated_loudness(arr))
    if not np.isfinite(lufs):
        return -70.0
    return lufs


def true_peak_linear(audio: np.ndarray, oversample: int = 4) -> float:
    """Estimate inter-sample true peak using 4x polyphase oversampling."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if len(arr) < 16:
        return float(np.max(np.abs(arr)))
    up = resample_poly(arr, oversample, 1, axis=0)
    return float(np.max(np.abs(up)))


def true_peak_dbtp(audio: np.ndarray) -> float:
    pk = true_peak_linear(audio)
    return -120.0 if pk <= 1e-12 else float(20.0 * np.log10(pk))


def true_peak_limit(
    stereo: np.ndarray,
    target_dbtp: float = -1.0,
    sample_rate: int = 44100,
    release_ms: float = 65.0,
) -> np.ndarray:
    """Apply a smooth lookahead true-peak limiter capped at ``target_dbtp`` (default -1 dBTP).

    Math in plain language:
        Unlike plain peak normalization (which turns the entire song down if one
        single snare hit pokes above 0 dBFS), a lookahead limiter briefly dips
        the gain envelope around rare peaks so perceived loudness stays matched
        to the original while guaranteeing inter-sample peaks never clip a DAC.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0:
        return arr

    ceiling = 10.0 ** (float(target_dbtp) / 20.0)
    # Use 4x oversampled envelope mapped back to sample rate to catch inter-sample peaks
    if len(arr) >= 16:
        up = np.abs(resample_poly(arr, 4, 1, axis=0))
        peak_env = np.max(up.reshape(-1, 4, arr.shape[1]), axis=(1, 2))
        n = min(len(peak_env), len(arr))
        sample_peak = np.maximum(np.max(np.abs(arr), axis=1), 0.0)
        sample_peak[:n] = np.maximum(sample_peak[:n], peak_env[:n])
    else:
        sample_peak = np.max(np.abs(arr), axis=1)

    if float(np.max(sample_peak)) <= ceiling:
        return arr.copy()

    desired_gain = np.where(sample_peak > ceiling, ceiling / (sample_peak + 1e-12), 1.0)
    # Short centered lookahead smoothing avoids zipper distortion
    lookahead = max(3, int(round(0.002 * sample_rate)))
    if lookahead % 2 == 0:
        lookahead += 1

    # One-pass fast-attack, exponential-release gain computer
    gain = np.ones_like(desired_gain)
    release_coeff = float(np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sample_rate)))
    # Pre-shape dips slightly ahead of transients using minimum filter approximation via forward/backward pass
    cur = 1.0
    for i in range(len(desired_gain)):
        g = desired_gain[i]
        if g < cur:
            cur = g
        else:
            cur = release_coeff * cur + (1.0 - release_coeff) * g
        gain[i] = cur

    # Smooth micro-corners slightly then enforce strict ceiling on true peaks
    smooth_gain = np.minimum(gain, uniform_filter1d(gain, size=lookahead))
    out = arr * smooth_gain[:, None]
    post_tp = true_peak_linear(out)
    if post_tp > ceiling:
        out = out * (ceiling / (post_tp + 1e-12))
    return out.astype(np.float64)


def match_loudness(
    render: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    target_dbtp: float = -1.0,
) -> np.ndarray:
    """Match ``render`` integrated LUFS to ``reference`` and true-peak limit at ``target_dbtp``."""
    arr = np.asarray(render, dtype=np.float64)
    if arr.size == 0 or reference.size == 0:
        return arr

    ref_lufs = measure_lufs(reference, sample_rate)
    cur_lufs = measure_lufs(arr, sample_rate)
    if cur_lufs <= -65.0 or ref_lufs <= -65.0:
        return true_peak_limit(arr, target_dbtp=target_dbtp, sample_rate=sample_rate)

    # Cap extreme blind gain boosts for near-silent renders
    delta_db = max(-24.0, min(24.0, ref_lufs - cur_lufs))
    gained = arr * (10.0 ** (delta_db / 20.0))
    limited = true_peak_limit(gained, target_dbtp=target_dbtp, sample_rate=sample_rate)

    # Single gentle trim iteration if heavy limiting slightly pulled LUFS down
    post_lufs = measure_lufs(limited, sample_rate)
    residual_db = ref_lufs - post_lufs
    if abs(residual_db) > 0.35 and residual_db > 0:
        limited = true_peak_limit(
            limited * (10.0 ** (min(residual_db, 4.0) / 20.0)),
            target_dbtp=target_dbtp,
            sample_rate=sample_rate,
        )
    return limited


def analyze_clarity_metrics(audio: np.ndarray, sample_rate: int) -> ClarityMetrics:
    """Measure LUFS, true peak, spectral centroid, and per-band energy (dB)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)

    lufs = measure_lufs(arr, sample_rate)
    tp_db = true_peak_dbtp(arr)

    left, right = arr[:, 0], arr[:, 1]
    n_fft = 4096
    if len(left) < n_fft:
        pad_l = np.zeros(n_fft, dtype=np.float64)
        pad_r = np.zeros(n_fft, dtype=np.float64)
        pad_l[: len(left)] = left
        pad_r[: len(right)] = right
        frames_l, frames_r = pad_l[None, :], pad_r[None, :]
    else:
        max_frames = 64
        hop = max(n_fft // 2, (len(left) - n_fft) // max(1, max_frames - 1))
        starts = list(range(0, len(left) - n_fft + 1, hop))[:max_frames]
        frames_l = np.stack([left[s : s + n_fft] for s in starts], axis=0)
        frames_r = np.stack([right[s : s + n_fft] for s in starts], axis=0)

    win = np.hanning(n_fft)
    spec_l = np.abs(np.fft.rfft(frames_l * win[None, :], axis=1))
    spec_r = np.abs(np.fft.rfft(frames_r * win[None, :], axis=1))
    avg_mag = 0.5 * (np.mean(spec_l, axis=0) + np.mean(spec_r, axis=0))
    power = 0.5 * (np.mean(spec_l * spec_l, axis=0) + np.mean(spec_r * spec_r, axis=0))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    mag_sum = float(np.sum(avg_mag))
    centroid_hz = float(np.sum(freqs * avg_mag) / mag_sum) if mag_sum > 1e-12 else 0.0

    def _band_db(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return -120.0
        mean_pow = float(np.mean(power[mask]))
        return -120.0 if mean_pow <= 1e-18 else float(10.0 * np.log10(mean_pow))

    nyq = 0.5 * float(sample_rate) + 1.0
    return ClarityMetrics(
        lufs=round(lufs, 2),
        true_peak_dbtp=round(tp_db, 2),
        spectral_centroid_hz=round(centroid_hz, 1),
        low_db=round(_band_db(20.0, 250.0), 2),
        mid_db=round(_band_db(250.0, 4000.0), 2),
        high_db=round(_band_db(4000.0, nyq), 2),
        air_db=round(_band_db(4000.0, min(16000.0, nyq)), 2),
    )


def compare_clarity(
    original: np.ndarray,
    render: np.ndarray,
    sample_rate: int,
) -> dict[str, object]:
    """Return side-by-side ClarityMetrics and exact dB/LU/Hz deltas."""
    m_orig = analyze_clarity_metrics(original, sample_rate)
    m_ren = analyze_clarity_metrics(render, sample_rate)
    return {
        "original": m_orig.to_dict(),
        "render": m_ren.to_dict(),
        "delta": {
            "lufs": round(m_ren.lufs - m_orig.lufs, 2),
            "spectral_centroid_hz": round(m_ren.spectral_centroid_hz - m_orig.spectral_centroid_hz, 1),
            "low_db": round(m_ren.low_db - m_orig.low_db, 2),
            "mid_db": round(m_ren.mid_db - m_orig.mid_db, 2),
            "high_db": round(m_ren.high_db - m_orig.high_db, 2),
            "air_db": round(m_ren.air_db - m_orig.air_db, 2),
        },
    }
