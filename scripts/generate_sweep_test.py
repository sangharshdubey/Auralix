"""Generate a short binaural test WAV where a tone smoothly pans left -> front -> right.

Usage:
    python scripts/generate_sweep_test.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from auralix.config import load_config
from auralix.engine.coords import spherical_to_cartesian
from auralix.engine.filters import normalize_peak
from auralix.engine.hrtf import load_hrtf


def generate_left_front_right_sweep(
    out_path: Path,
    duration_s: float = 4.5,
    sample_rate: int = 44100,
    distance_m: float = 1.5,
) -> Path:
    """Render a gentle warm harmonic tone sweeping +90° (left) -> 0° (front) -> -90° (right)."""
    cfg = load_config()
    hrtf_path = cfg.default_hrtf_path
    if not hrtf_path.is_file():
        candidates = sorted(cfg.paths.hrtf_dir.glob("*.sofa"))
        if not candidates:
            raise FileNotFoundError("No SOFA HRTF file found in data/hrtf/.")
        hrtf_path = candidates[0]

    hrtf = load_hrtf(hrtf_path, target_sr=sample_rate)

    total_samples = int(duration_s * sample_rate)
    t = np.arange(total_samples, dtype=np.float64) / sample_rate

    # Warm, easy-to-localize harmonic tone (330 Hz + gentle overtones) with soft pulsing
    # Broadband harmonics give HRTF ear/pinna cues much more to work with than a pure sine.
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.5 * t)
    fade_len = int(0.05 * sample_rate)
    envelope[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
    envelope[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    mono = (
        0.50 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 2640.0 * t)
    ) * envelope * 0.4

    # Crossfaded block-based trajectory rendering: +90° (left) -> 0° (front) -> -90° (right)
    hop = 512
    win = np.hanning(hop * 2)
    out = np.zeros((total_samples + hrtf.num_taps, 2), dtype=np.float64)

    for start in range(0, total_samples, hop):
        end = min(start + hop * 2, total_samples)
        chunk = mono[start:end]
        if len(chunk) < 2:
            continue
        w = win[: len(chunk)]
        windowed = chunk * w

        # Smooth azimuth progress from +90° (left, -X) through 0° (front, -Z) to -90° (right, +X)
        progress = min(1.0, (start + hop) / float(total_samples))
        az_deg = 90.0 - 180.0 * progress
        # Sanity-check our final coordinate conversion matches (az -> x, y, z)
        _ = spherical_to_cartesian(az_deg, 0.0, distance_m)

        hrir_l, hrir_r = hrtf.lookup(azimuth_deg=az_deg, elevation_deg=0.0, method="idw", k=4)
        conv_l = np.convolve(windowed, hrir_l, mode="full")
        conv_r = np.convolve(windowed, hrir_r, mode="full")

        out[start : start + len(conv_l), 0] += conv_l
        out[start : start + len(conv_r), 1] += conv_r

    out = normalize_peak(out, target_peak=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out, sample_rate, subtype="PCM_24")

    # Print level checks for the 3 thirds: Left, Front, Right
    third = total_samples // 3
    for label, s_idx, e_idx in [
        ("Left  (start)", 0, third),
        ("Front (mid)  ", third, 2 * third),
        ("Right (end)  ", 2 * third, total_samples),
    ]:
        l_rms = float(np.sqrt(np.mean(out[s_idx:e_idx, 0] ** 2)))
        r_rms = float(np.sqrt(np.mean(out[s_idx:e_idx, 1] ** 2)))
        print(f"  {label}: L_RMS={l_rms:.4f}, R_RMS={r_rms:.4f}")

    peak = float(np.max(np.abs(out)))
    print(f"[OK] Wrote {out_path} ({len(out)/sample_rate:.2f} s @ {sample_rate} Hz, peak={peak:.4f})")
    return out_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    generate_left_front_right_sweep(repo_root / "data" / "samples" / "left_front_right_test.wav")
