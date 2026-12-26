"""Stem energy, stereo width, and spectral content analyzer.

Used by ``auralix.ai.placement`` so initial 3D object placement responds to the
actual musical content of each stem instead of relying purely on hard-coded positions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class StemMetrics:
    """Acoustic summary metrics extracted from one stereo (or mono) stem."""

    stem_id: str
    rms: float
    peak: float
    stereo_width: float          # 0.0 (pure mono) -> 1.0 (pure side / very wide)
    lr_balance: float            # -1.0 (hard left) -> 0.0 (center) -> +1.0 (hard right)
    spectral_centroid_hz: float  # energy-weighted average frequency (brightness)
    low_ratio: float             # share of energy < 250 Hz
    mid_ratio: float             # share of energy 250 Hz - 4 kHz
    high_ratio: float            # share of energy > 4 kHz
    relative_energy: float = 0.25

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def analyze_stem(stem_id: str, audio: np.ndarray, sample_rate: int) -> StemMetrics:
    """Compute energy, Mid/Side stereo width, L/R balance, and spectral features.

    Math in plain language:
        1. RMS energy: sqrt(mean(x^2)), matching perceived average loudness.
        2. Mid/Side decomposition:
               Mid  = (L + R) / sqrt(2)   (energy shared by both ears -> center)
               Side = (L - R) / sqrt(2)   (difference between ears -> width)
               stereo_width = Side_RMS / (Mid_RMS + Side_RMS)
           A pure mono stem has Side = 0, giving width = 0.
        3. L/R balance:
               balance = (R_RMS - L_RMS) / (R_RMS + L_RMS)
           Negative leans left, positive leans right.
        4. Spectral centroid:
               f_c = sum(f * |X(f)|) / sum(|X(f)|)
           Higher values mean brighter sounds (vocals, hats, synth leads).
    """
    stereo = _ensure_stereo(audio)
    if stereo.shape[0] == 0:
        return StemMetrics(
            stem_id=stem_id,
            rms=0.0,
            peak=0.0,
            stereo_width=0.0,
            lr_balance=0.0,
            spectral_centroid_hz=0.0,
            low_ratio=0.0,
            mid_ratio=0.0,
            high_ratio=0.0,
        )

    left = stereo[:, 0]
    right = stereo[:, 1]

    rms = float(np.sqrt(np.mean(stereo * stereo)))
    peak = float(np.max(np.abs(stereo)))

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    mid = (left + right) * inv_sqrt2
    side = (left - right) * inv_sqrt2
    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    stereo_width = float(np.clip(side_rms / (mid_rms + side_rms + 1e-12), 0.0, 1.0))

    l_rms = float(np.sqrt(np.mean(left * left)))
    r_rms = float(np.sqrt(np.mean(right * right)))
    lr_balance = float(np.clip((r_rms - l_rms) / (r_rms + l_rms + 1e-12), -1.0, 1.0))

    # Spectral analysis via averaged Hann-windowed FFT frames across BOTH channels
    # (averaging |X_L| and |X_R| prevents antiphase stereo energy from canceling out).
    n_samples = len(left)
    n_fft = min(4096, max(256, 1 << int(np.floor(np.log2(max(256, n_samples))))))
    if n_samples < n_fft:
        pad_l = np.zeros(n_fft, dtype=np.float64)
        pad_r = np.zeros(n_fft, dtype=np.float64)
        pad_l[:n_samples] = left
        pad_r[:n_samples] = right
        frames_l = pad_l[None, :]
        frames_r = pad_r[None, :]
    else:
        max_frames = 32
        hop = max(n_fft // 2, (n_samples - n_fft) // max(1, max_frames - 1))
        starts = list(range(0, n_samples - n_fft + 1, hop))[:max_frames]
        frames_l = np.stack([left[s : s + n_fft] for s in starts], axis=0)
        frames_r = np.stack([right[s : s + n_fft] for s in starts], axis=0)

    window = np.hanning(n_fft)
    spec_l = np.abs(np.fft.rfft(frames_l * window[None, :], axis=1))
    spec_r = np.abs(np.fft.rfft(frames_r * window[None, :], axis=1))
    avg_mag = 0.5 * (np.mean(spec_l, axis=0) + np.mean(spec_r, axis=0))
    power = 0.5 * (np.mean(spec_l * spec_l, axis=0) + np.mean(spec_r * spec_r, axis=0))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    mag_sum = float(np.sum(avg_mag))
    centroid_hz = float(np.sum(freqs * avg_mag) / mag_sum) if mag_sum > 1e-12 else 0.0

    total_pow = float(np.sum(power))
    if total_pow > 1e-12:
        low_ratio = float(np.sum(power[freqs < 250.0]) / total_pow)
        mid_ratio = float(np.sum(power[(freqs >= 250.0) & (freqs <= 4000.0)]) / total_pow)
        high_ratio = float(np.sum(power[freqs > 4000.0]) / total_pow)
    else:
        low_ratio = mid_ratio = high_ratio = 0.0

    return StemMetrics(
        stem_id=stem_id,
        rms=round(rms, 6),
        peak=round(peak, 6),
        stereo_width=round(stereo_width, 4),
        lr_balance=round(lr_balance, 4),
        spectral_centroid_hz=round(centroid_hz, 1),
        low_ratio=round(low_ratio, 4),
        mid_ratio=round(mid_ratio, 4),
        high_ratio=round(high_ratio, 4),
    )


def analyze_stems(
    stems: Mapping[str, np.ndarray | Path],
    sample_rate: int | None = None,
) -> dict[str, StemMetrics]:
    """Analyze a dictionary of stem waveforms or WAV paths and normalize relative energy."""
    raw: dict[str, StemMetrics] = {}
    for stem_id, item in stems.items():
        if isinstance(item, (str, Path)):
            data, sr = sf.read(str(item), dtype="float64", always_2d=True)
            raw[stem_id] = analyze_stem(stem_id, data, int(sr))
        else:
            if sample_rate is None:
                raise ValueError("sample_rate must be provided when analyzing NumPy arrays.")
            raw[stem_id] = analyze_stem(stem_id, item, int(sample_rate))

    total_rms = sum(m.rms for m in raw.values())
    if total_rms <= 1e-12:
        return raw

    return {
        stem_id: StemMetrics(
            stem_id=m.stem_id,
            rms=m.rms,
            peak=m.peak,
            stereo_width=m.stereo_width,
            lr_balance=m.lr_balance,
            spectral_centroid_hz=m.spectral_centroid_hz,
            low_ratio=m.low_ratio,
            mid_ratio=m.mid_ratio,
            high_ratio=m.high_ratio,
            relative_energy=round(m.rms / total_rms, 4),
        )
        for stem_id, m in raw.items()
    }
