"""Distance attenuation, air absorption low-pass filtering, and normalization.

All DSP steps include plain-language explanations of the underlying math.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def distance_attenuation_gain(
    distance_m: float,
    reference_distance_m: float = 1.0,
    min_distance_m: float = 0.25,
) -> float:
    """Compute amplitude roll-off using the inverse-distance law.

    Math in plain language:
        In open air, sound pressure amplitude falls inversely with distance:
            gain = d_ref / max(d, d_min)
        So doubling the distance (e.g. 1 m -> 2 m) cuts amplitude in half (-6 dB).
        Clamping ``d`` to ``d_min`` prevents division by zero or extreme gain spikes
        when an object is dragged right onto the listener's head.
    """
    effective_d = max(float(distance_m), float(min_distance_m))
    return float(reference_distance_m) / effective_d


def air_absorption_cutoff_hz(
    distance_m: float,
    reference_distance_m: float = 4.0,
    max_distance_m: float = 18.0,
    cutoff_near_hz: float = 20000.0,
    cutoff_far_hz: float = 7500.0,
) -> float:
    """Map distance to a gentle low-pass cutoff frequency to simulate air absorption.

    Math in plain language:
        Air absorbs high frequencies gradually over longer distances. To avoid
        dulling normal studio/stage distances (< 4 m), absorption only begins
        beyond ``reference_distance_m`` (default 4.0 m) and caps at a gentle
        ``cutoff_far_hz`` (7.5 kHz):
            t = clamp((d - d_start) / (d_max - d_start), 0, 1)
            f_c = f_near * (f_far / f_near) ** t
    """
    if max_distance_m <= reference_distance_m:
        return float(cutoff_near_hz)
    t = (float(distance_m) - float(reference_distance_m)) / (
        float(max_distance_m) - float(reference_distance_m)
    )
    t = max(0.0, min(1.0, t))
    return float(cutoff_near_hz) * ((float(cutoff_far_hz) / float(cutoff_near_hz)) ** t)


def apply_air_absorption(
    signal: np.ndarray,
    sample_rate: int,
    distance_m: float,
    reference_distance_m: float = 4.0,
    max_distance_m: float = 18.0,
    cutoff_near_hz: float = 20000.0,
    cutoff_far_hz: float = 7500.0,
) -> np.ndarray:
    """Apply a gentle 2nd-order Butterworth low-pass filter scaled by distance.

    When the source is at or closer than ``reference_distance_m`` (or the cutoff
    is very close to Nyquist), the signal is returned unchanged to avoid needless
    phase distortion.
    """
    if distance_m <= reference_distance_m or len(signal) == 0:
        return signal

    nyquist = 0.5 * float(sample_rate)
    cutoff = air_absorption_cutoff_hz(
        distance_m=distance_m,
        reference_distance_m=reference_distance_m,
        max_distance_m=max_distance_m,
        cutoff_near_hz=cutoff_near_hz,
        cutoff_far_hz=cutoff_far_hz,
    )
    if cutoff >= nyquist * 0.92:
        return signal

    norm_cutoff = max(1e-4, min(0.99, cutoff / nyquist))
    sos = butter(2, norm_cutoff, btype="lowpass", output="sos")
    return sosfilt(sos, signal).astype(np.float64)


def normalize_peak(stereo: np.ndarray, target_peak: float = 0.98) -> np.ndarray:
    """Normalize stereo audio so its absolute peak never exceeds ``target_peak``.

    Math in plain language:
        Find the single loudest sample magnitude across both ears:
            peak = max(|x[n, c]|)
        If ``peak > target_peak``, multiply the entire signal by:
            scale = target_peak / peak
        Notice we only scale DOWN when peaking above ``target_peak`` so quiet
        sources (like a distant object in a unit test) stay genuinely quieter
        than close sources while guaranteeing zero clipping (peak <= 1.0).
    """
    if stereo.size == 0:
        return stereo
    peak = float(np.max(np.abs(stereo)))
    if peak > target_peak and peak > 0.0:
        return (stereo * (float(target_peak) / peak)).astype(np.float64)
    return stereo.astype(np.float64)
