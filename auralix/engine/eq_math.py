"""10–16 band RBJ parametric EQ math, combined-peak headroom, and AutoEq parser.

Uses the exact Robert Bristow-Johnson (RBJ) Audio EQ Cookbook biquad formulas
so offline Python rendering and live Web Audio ``BiquadFilterNode`` processing
match mathematically across all frequencies, gains, and Q values.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
from scipy.signal import sosfilt

from auralix.engine.scene import EqBand, EqFilterType, OutputPreset, OutputTuningConfig

# Standard 10-band ISO octave parametric layout (default starting points)
DEFAULT_BAND_SPECS: tuple[tuple[str, EqFilterType, float, float], ...] = (
    ("b1", "lowshelf", 31.25, 0.707),
    ("b2", "peaking", 62.5, 1.0),
    ("b3", "peaking", 125.0, 1.0),
    ("b4", "peaking", 250.0, 1.0),
    ("b5", "peaking", 500.0, 1.0),
    ("b6", "peaking", 1000.0, 1.0),
    ("b7", "peaking", 2000.0, 1.0),
    ("b8", "peaking", 4000.0, 1.0),
    ("b9", "peaking", 8000.0, 1.0),
    ("b10", "highshelf", 16000.0, 0.707),
)

# Honest starting-point curves (NOT measured calibration for specific hardware models)
OUTPUT_PRESET_LABELS: dict[OutputPreset, str] = {
    "headphones": "Headphones (Flat Reference · Starting Point)",
    "earbuds": "Earbuds (Starting Point)",
    "speakers": "Speakers (Starting Point · Stereo Pan)",
}

OUTPUT_PRESET_GAINS_DB: dict[OutputPreset, tuple[float, ...]] = {
    "headphones": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "earbuds": (1.5, 2.0, 1.0, -0.5, -0.5, 0.0, 0.5, 1.5, 1.5, 1.0),
    "speakers": (-3.0, -2.0, -1.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.5),
}

_PREAMP_RE = re.compile(r"^\s*Preamp:\s*([+-]?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)
_FILTER_RE = re.compile(
    r"^\s*Filter\s+\d+:\s*(ON|OFF)\s+(LSC|LS|PK|HSC|HS)\s+Fc\s+(\d+(?:\.\d+)?)\s*Hz\s+"
    r"Gain\s+([+-]?\d+(?:\.\d+)?)\s*dB(?:\s+Q\s+(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)

_AUTOEQ_TYPE_MAP: dict[str, EqFilterType] = {
    "LSC": "lowshelf",
    "LS": "lowshelf",
    "PK": "peaking",
    "HSC": "highshelf",
    "HS": "highshelf",
}


def default_bands_for_preset(preset: OutputPreset) -> list[EqBand]:
    """Return a fresh list of 10 starting-point EQ bands for ``preset``."""
    gains = OUTPUT_PRESET_GAINS_DB[preset]
    return [
        EqBand(id=bid, type=ftype, freq_hz=freq, gain_db=gain, q=q, enabled=True)
        for (bid, ftype, freq, q), gain in zip(DEFAULT_BAND_SPECS, gains)
    ]


def default_tuning_for_preset(preset: OutputPreset) -> OutputTuningConfig:
    """Return the starting-point ``OutputTuningConfig`` for ``preset``."""
    return OutputTuningConfig(
        preset=preset,
        profile_name=OUTPUT_PRESET_LABELS[preset],
        is_autoeq=False,
        autoeq_preamp_db=None,
        eq_bypass=False,
        bands=default_bands_for_preset(preset),
    )


def rbj_biquad_coeffs(
    filter_type: EqFilterType,
    freq_hz: float,
    gain_db: float,
    q: float,
    sample_rate: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute normalized RBJ Audio EQ Cookbook biquad coefficients ``(b0, b1, b2, 1.0, a1, a2)``.

    Math in plain language:
        Web Audio's ``BiquadFilterNode`` uses the exact RBJ second-order IIR formulas:
            H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
        Computing the exact same coefficients in Python ensures live playback and
        offline WAV export share identical frequency and phase response.
    """
    sr = float(sample_rate)
    fc = max(10.0, min(float(freq_hz), 0.49 * sr))
    gain = float(gain_db)
    q_val = max(0.1, float(q))

    if abs(gain) < 1e-6:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    a_amp = 10.0 ** (gain / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q_val)

    if filter_type == "peaking":
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif filter_type == "lowshelf":
        sqrt_a = math.sqrt(a_amp)
        two_sqrt_a_alpha = 2.0 * sqrt_a * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif filter_type == "highshelf":
        sqrt_a = math.sqrt(a_amp)
        two_sqrt_a_alpha = 2.0 * sqrt_a * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        raise ValueError(f"Unsupported filter type: '{filter_type}'")

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, 1.0, a1 * inv_a0, a2 * inv_a0)


def compute_eq_response_db(
    bands: Sequence[EqBand],
    freqs_hz: Sequence[float] | np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Evaluate the combined EQ magnitude response in dB across ``freqs_hz``.

    Math in plain language:
        When filters are placed in series (cascaded), their frequency responses
        multiply — which means overlapping adjacent boosts add together in dB:
            |H_total(w)| = prod_k |H_k(e^(j*w))|
            response_dB(w) = 20 * log10(|H_total(w)|)
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if freqs.size == 0:
        return np.zeros(0, dtype=np.float64)

    w = 2.0 * np.pi * freqs / float(sample_rate)
    ejw1 = np.exp(-1j * w)
    ejw2 = ejw1 * ejw1
    total_mag = np.ones_like(freqs, dtype=np.float64)

    for band in bands:
        if not band.enabled or abs(band.gain_db) < 1e-6:
            continue
        b0, b1, b2, _a0, a1, a2 = rbj_biquad_coeffs(
            band.type, band.freq_hz, band.gain_db, band.q, sample_rate
        )
        num = b0 + b1 * ejw1 + b2 * ejw2
        den = 1.0 + a1 * ejw1 + a2 * ejw2
        total_mag *= np.abs(num) / np.maximum(np.abs(den), 1e-18)

    return 20.0 * np.log10(np.maximum(total_mag, 1e-12))


def compute_eq_peak_and_headroom_db(
    bands: Sequence[EqBand],
    sample_rate: float,
    autoeq_preamp_db: float | None = None,
    num_points: int = 512,
) -> tuple[float, float]:
    """Return ``(combined_peak_db, headroom_trim_db)`` without double attenuation.

    Non-stacking AutoEq rule:
        1. Compute exact peak of the combined response over ``num_points``
           log-spaced frequencies from 20 Hz to ``min(20000, 0.49 * sample_rate)``.
        2. ``auto_trim_db = min(0.0, -combined_peak_db)`` prevents any summed
           boost from exceeding 0 dB.
        3. If an AutoEq file supplied ``autoeq_preamp_db``, take the safer single
           value ``min(auto_trim_db, min(0.0, autoeq_preamp_db))`` instead of
           adding both trims together.
    """
    f_max = min(20000.0, 0.49 * float(sample_rate))
    freqs = np.geomspace(20.0, max(25.0, f_max), int(max(64, num_points)))
    resp_db = compute_eq_response_db(bands, freqs, sample_rate)
    peak_db = float(np.max(resp_db)) if resp_db.size else 0.0
    auto_trim_db = min(0.0, -peak_db)

    if autoeq_preamp_db is not None:
        preamp_trim = min(0.0, float(autoeq_preamp_db))
        headroom_db = min(auto_trim_db, preamp_trim)
    else:
        headroom_db = auto_trim_db

    return (round(peak_db, 4), round(headroom_db, 4))


def parse_autoeq_txt(text: str, profile_name: str = "") -> tuple[list[EqBand], float | None, str]:
    """Parse an AutoEq ParametricEQ ``.txt`` profile into ``(bands, preamp_db, name)``.

    Supports ``LSC``/``LS`` (lowshelf), ``PK`` (peaking), and ``HSC``/``HS`` (highshelf).
    Skipped ``OFF`` filters are ignored cleanly. Preserves up to 16 active bands.
    """
    if not text or not text.strip():
        raise ValueError("AutoEq profile file is empty.")

    preamp_db: float | None = None
    bands: list[EqBand] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        pre_match = _PREAMP_RE.match(line)
        if pre_match:
            preamp_db = max(-24.0, min(12.0, float(pre_match.group(1))))
            continue

        filt_match = _FILTER_RE.match(line)
        if filt_match:
            state, raw_type, raw_fc, raw_gain, raw_q = filt_match.groups()
            if state.upper() != "ON":
                continue
            ftype = _AUTOEQ_TYPE_MAP[raw_type.upper()]
            freq_hz = max(20.0, min(20000.0, float(raw_fc)))
            gain_db = max(-18.0, min(18.0, float(raw_gain)))
            default_q = 0.707 if ftype in ("lowshelf", "highshelf") else 1.0
            q_val = max(0.2, min(10.0, float(raw_q) if raw_q is not None else default_q))
            if len(bands) < 16:
                bands.append(
                    EqBand(
                        id=f"aeq{len(bands) + 1}",
                        type=ftype,
                        freq_hz=round(freq_hz, 2),
                        gain_db=round(gain_db, 2),
                        q=round(q_val, 3),
                        enabled=True,
                    )
                )

    if not bands:
        raise ValueError(
            "No valid AutoEq filters found. Expected lines like 'Filter 1: ON PK Fc 100 Hz Gain -2.5 dB Q 1.4'."
        )

    clean_name = profile_name.strip() or "Imported AutoEq Profile"
    return bands, preamp_db, clean_name


def apply_parametric_eq(
    stereo: np.ndarray,
    sample_rate: float,
    bands: Sequence[EqBand],
    *,
    bypass: bool = False,
    autoeq_preamp_db: float | None = None,
) -> tuple[np.ndarray, float]:
    """Apply pre-EQ combined-peak headroom + cascaded RBJ biquads to stereo audio.

    Does **not** apply loudness matching or the final true-peak limiter so the
    caller can execute the unified master chain exactly once:
        ``EQ + Headroom -> Measure LUFS -> Apply Match Trim -> Final Limiter``
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0 or bypass:
        return arr.copy(), 0.0

    active_sos = [
        rbj_biquad_coeffs(b.type, b.freq_hz, b.gain_db, b.q, sample_rate)
        for b in bands
        if b.enabled and abs(b.gain_db) >= 1e-6
    ]
    if not active_sos:
        headroom_db = min(0.0, float(autoeq_preamp_db)) if autoeq_preamp_db is not None else 0.0
        if headroom_db < 0.0:
            return arr * (10.0 ** (headroom_db / 20.0)), headroom_db
        return arr.copy(), 0.0

    _peak_db, headroom_db = compute_eq_peak_and_headroom_db(
        bands, sample_rate, autoeq_preamp_db=autoeq_preamp_db
    )
    pre_gain = 10.0 ** (headroom_db / 20.0)
    out = arr * pre_gain
    sos = np.asarray(active_sos, dtype=np.float64)
    axis = 0
    out = sosfilt(sos, out, axis=axis)
    return out.astype(np.float64), headroom_db
