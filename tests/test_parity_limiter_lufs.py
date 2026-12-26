"""Phase C tests: 4x look-ahead true-peak limiter verified by an independent 8x Kaiser meter + LUFS parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

from auralix.engine.clarity import measure_lufs
from auralix.engine.true_peak_limiter import limit_true_peak_lookahead

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "limiter_lufs_parity.json"


def independent_true_peak_dbtp(stereo: np.ndarray, oversample: int = 8) -> float:
    """Independent verification meter using a MUCH longer 8x Kaiser-windowed FIR.

    Deliberately separate from the limiter's own 4x 32-tap Blackman-sinc detector
    so we never validate a limiter against itself.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    up = resample_poly(arr, oversample, 1, axis=0, window=("kaiser", 9.0))
    pk = float(np.max(np.abs(up)))
    return -120.0 if pk <= 1e-12 else float(20.0 * math.log10(pk))


def test_limiter_catches_intersample_peaks_verified_by_independent_8x_meter() -> None:
    sr = 44100
    n = 4096
    t = np.arange(n, dtype=np.float64)
    # Worst-case fs/4 sine shifted by pi/4: digital samples stay at 0.707*A
    # while true inter-sample analog peaks reach 1.0*A (+3.01 dB higher!).
    amp = 1.15
    wave = amp * np.sin(0.5 * np.pi * t + 0.25 * np.pi)
    stereo = np.stack([wave, wave], axis=1)

    sample_peak_db = 20.0 * math.log10(float(np.max(np.abs(stereo))))
    assert sample_peak_db < -1.0  # Digital samples look safe!
    assert independent_true_peak_dbtp(stereo) > 0.5  # Analog waveform actually clips!

    limited, gr_db = limit_true_peak_lookahead(stereo, sr, ceiling_dbtp=-1.0)
    indep_tp = independent_true_peak_dbtp(limited, oversample=8)
    assert gr_db < -1.5
    assert indep_tp <= -0.95, f"Independent 8x meter detected overshoot: {indep_tp:.3f} dBTP"


def test_limiter_monotonic_ramp_attack_has_no_overshoot_on_step_burst() -> None:
    sr = 44100
    stereo = np.zeros((2048, 2), dtype=np.float64)
    # Loud 2.0-amplitude burst starting abruptly at sample 500
    t = np.arange(600, dtype=np.float64) / sr
    burst = 2.0 * np.sin(2.0 * np.pi * 1000.0 * t)
    stereo[500:1100, 0] = burst
    stereo[500:1100, 1] = burst

    limited, gr_db = limit_true_peak_lookahead(stereo, sr, ceiling_dbtp=-1.0, lookahead_ms=2.0, release_ms=65.0)
    assert gr_db < -6.0
    assert independent_true_peak_dbtp(limited, oversample=8) <= -0.95

    # Quiet region before the look-ahead ramp stays untouched
    assert float(np.max(np.abs(limited[:350]))) == 0.0
    # Wait for smooth attenuation (no hard clipping plateau above ceiling)
    ceiling_lin = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(limited))) <= ceiling_lin + 1e-3


def test_limiter_passes_quiet_signal_bit_exact() -> None:
    sr = 44100
    t = np.arange(4096, dtype=np.float64) / sr
    quiet = np.stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1)
    limited, gr_db = limit_true_peak_lookahead(quiet, sr, ceiling_dbtp=-1.0)
    assert gr_db == 0.0
    assert np.array_equal(limited, quiet)


def test_limiter_and_lufs_parity_fixture_matches_python() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing parity fixture: {FIXTURE_PATH}"
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    sr = int(fixture["sample_rate"])

    # Recreate deterministic test burst used in JS parity check
    n = int(fixture["burst_samples"])
    t = np.arange(n, dtype=np.float64) / sr
    env = np.where((t >= 0.05) & (t < 0.10), 1.6, 0.25)
    sig = env * (0.65 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.35 * np.sin(2.0 * np.pi * 3200.0 * t))
    stereo = np.stack([sig, sig * 0.9], axis=1)

    limited, gr_db = limit_true_peak_lookahead(stereo, sr, ceiling_dbtp=-1.0)
    assert gr_db == pytest.approx(fixture["limiter"]["peak_gr_db"], abs=0.01)
    assert independent_true_peak_dbtp(limited, oversample=8) <= -0.95

    # Deterministic 1-second multi-tone signal for LUFS parity
    n_lufs = int(fixture["lufs"]["num_samples"])
    t2 = np.arange(n_lufs, dtype=np.float64) / sr
    sig_lufs = 0.25 * np.sin(2.0 * np.pi * 440.0 * t2) + 0.18 * np.sin(2.0 * np.pi * 1800.0 * t2)
    stereo_lufs = np.stack([sig_lufs, sig_lufs * 0.85], axis=1)
    py_lufs = measure_lufs(stereo_lufs, sr)
    assert py_lufs == pytest.approx(fixture["lufs"]["integrated_lufs"], abs=0.01)
