"""Tests for the Detail control (0-100%, default 0%): upward compression, gate, bass & transient preservation, residual bed alignment, and parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from auralix.engine.detail import apply_detail_processor, split_3band_lr4
from auralix.engine.output_tuning import render_scene_for_output
from auralix.engine.renderer import RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, DetailConfig, Vec3

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "detail_parity.json"


def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return -180.0 if r <= 1e-12 else 20.0 * math.log10(r)


def test_default_detail_is_zero_and_bypassed_bit_exact() -> None:
    cfg = DetailConfig()
    assert cfg.amount == 0.0
    assert cfg.enabled is True
    assert cfg.gate_threshold_db == -52.0

    sig = np.random.default_rng(7).normal(0, 0.1, size=(4096, 2))
    out_zero, lift0 = apply_detail_processor(sig, 44100, amount=0.0, enabled=True)
    out_off, lift_off = apply_detail_processor(sig, 44100, amount=80.0, enabled=False)
    assert lift0 == 0.0 and lift_off == 0.0
    assert np.array_equal(out_zero, sig)
    assert np.array_equal(out_off, sig)


def test_3band_causal_lr4_allpass_sums_flat() -> None:
    sr = 44100
    n = 16384
    imp = np.zeros((n, 2), dtype=np.float64)
    imp[0, :] = 1.0
    low, mid, high = split_3band_lr4(imp, sr)
    summed = low + mid + high

    mag_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(summed[:, 0])), 1e-12))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    band = (freqs >= 30.0) & (freqs <= 18000.0)
    assert float(np.max(np.abs(mag_db[band]))) < 0.15


def test_quiet_mid_and_high_lifted_while_hiss_below_gate_is_untouched() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr

    # Quiet 1 kHz mid tone at -34 dBFS (above -52 dBFS gate, below -18 dBFS threshold)
    amp_mid = 10.0 ** (-34.0 / 20.0)
    mid_sig = np.stack([amp_mid * np.sin(2.0 * np.pi * 1000.0 * t)] * 2, axis=1)
    mid_out, lift_mid = apply_detail_processor(mid_sig, sr, amount=100.0, side_boost_enabled=False)
    assert lift_mid > 1.5
    assert _rms_db(mid_out[sr // 4 :]) - _rms_db(mid_sig[sr // 4 :]) > 1.5

    # Quiet 7 kHz high tone at -36 dBFS
    amp_hi = 10.0 ** (-36.0 / 20.0)
    hi_sig = np.stack([amp_hi * np.sin(2.0 * np.pi * 7000.0 * t)] * 2, axis=1)
    hi_out, lift_hi = apply_detail_processor(hi_sig, sr, amount=100.0, side_boost_enabled=False)
    assert lift_hi > 2.0
    assert _rms_db(hi_out[sr // 4 :]) - _rms_db(hi_sig[sr // 4 :]) > 1.8

    # Very quiet hiss / stem artefacts at -66 dBFS (below -52 dBFS gate - 6 dB knee)
    rng = np.random.default_rng(11)
    hiss = rng.normal(0.0, 10.0 ** (-66.0 / 20.0), size=(sr, 2))
    hiss_out, lift_hiss = apply_detail_processor(hiss, sr, amount=100.0, gate_threshold_db=-52.0)
    assert lift_hiss == 0.0
    assert abs(_rms_db(hiss_out) - _rms_db(hiss)) < 0.05


def test_bass_and_loud_transients_preserved_before_loudness_trim() -> None:
    """Explicitly tests preservation BEFORE any loudness-matching trim (approved #3)."""
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr

    # 80 Hz bass tone at -14 dBFS -> untouched by Detail (< 0.3 dB)
    bass_amp = 10.0 ** (-14.0 / 20.0)
    bass = np.stack([bass_amp * np.sin(2.0 * np.pi * 80.0 * t)] * 2, axis=1)
    bass_out, _ = apply_detail_processor(bass, sr, amount=100.0, side_boost_enabled=True)
    assert abs(_rms_db(bass_out[sr // 4 :]) - _rms_db(bass[sr // 4 :])) < 0.3

    # Loud sharp transient burst (-6 dBFS peak, 20 ms) -> peak preserved (< 0.3 dB)
    burst = np.zeros((sr // 2, 2), dtype=np.float64)
    tb = np.arange(int(0.02 * sr), dtype=np.float64) / sr
    hit = (10.0 ** (-6.0 / 20.0)) * np.sin(2.0 * np.pi * 1200.0 * tb) * np.exp(-120.0 * tb)
    burst[4000 : 4000 + len(hit), 0] = hit
    burst[4000 : 4000 + len(hit), 1] = hit
    burst_lo, burst_mid, burst_hi = split_3band_lr4(burst, sr)
    xo_only = burst_lo + burst_mid + burst_hi
    burst_out, _ = apply_detail_processor(burst, sr, amount=100.0, side_boost_enabled=True)
    pk_in_db = 20.0 * math.log10(float(np.max(np.abs(burst))))
    pk_xo_db = 20.0 * math.log10(float(np.max(np.abs(xo_only))))
    pk_out_db = 20.0 * math.log10(float(np.max(np.abs(burst_out))))
    # Boost-only delta from upward compression / side lift is practically 0 dB (crest guard active)
    assert abs(pk_out_db - pk_xo_db) < 0.05
    # Overall peak including causal LR4 all-pass phase dispersion stays well within 0.5 dB
    assert abs(pk_out_db - pk_in_db) < 0.5


def test_centered_vocals_stay_centered_while_wide_mids_get_gentle_side_lift() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr

    # Centered vocal-like tone (L == R) -> side stays zero
    vocal = np.stack([0.12 * np.sin(2.0 * np.pi * 900.0 * t)] * 2, axis=1)
    v_out, _ = apply_detail_processor(vocal, sr, amount=100.0, side_boost_enabled=True)
    side_v = 0.5 * (v_out[:, 0] - v_out[:, 1])
    assert float(np.max(np.abs(side_v))) < 1e-12

    # Pure wide mid signal (L = -R) -> gets gentle <= +2.0 dB side boost
    w = 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
    wide = np.stack([w, -w], axis=1)
    w_no_side, _ = apply_detail_processor(wide, sr, amount=100.0, side_boost_enabled=False)
    w_side, _ = apply_detail_processor(wide, sr, amount=100.0, side_boost_enabled=True)
    delta_db = _rms_db(w_side[sr // 8 :]) - _rms_db(w_no_side[sr // 8 :])
    assert 0.5 < delta_db <= 2.15


def test_residual_bed_stays_time_aligned_through_output_chain() -> None:
    """Confirm a centered residual bed (`kind='bed'`) keeps zero sample lag (approved #5)."""
    sr = 44100
    n = 8192
    bed = np.zeros((n, 2), dtype=np.float64)
    bed[2000, :] = 0.5  # crisp impulse marker
    scene = AuralixScene(
        spatial_amount=1.0,
        detail=DetailConfig(enabled=False, amount=0.0),
        objects=[AudioObject(id="residual", name="Residual", kind="bed", position=Vec3(x=0.0, y=0.0, z=-1.0), gain=1.0)],
    )
    scene.output_tuning.preset = "speakers"
    cfg = RendererConfig(sample_rate=sr, normalize_output=False, loudness_match=False, air_absorption_enabled=False)
    out = render_scene_for_output(scene, {"residual": bed}, hrtf=None, config=cfg, include_eq=False)
    assert int(np.argmax(np.abs(out[:, 0]))) == 2000
    assert int(np.argmax(np.abs(out[:, 1]))) == 2000


def test_detail_parity_fixture_matches_python() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing parity fixture: {FIXTURE_PATH}"
    fx = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    sr = int(fx["sample_rate"])
    n = int(fx["num_samples"])
    t = np.arange(n, dtype=np.float64) / sr
    # Quiet 1.5 kHz mid + wide 5 kHz high + 80 Hz bass mix
    base = (
        0.15 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.025 * np.sin(2.0 * np.pi * 1500.0 * t)
    )
    wide = 0.02 * np.sin(2.0 * np.pi * 5000.0 * t)
    stereo = np.stack([base + wide, base - wide], axis=1)

    out, lift_db = apply_detail_processor(stereo, sr, amount=float(fx["amount"]), side_boost_enabled=True)
    assert _rms_db(out[sr // 4 :]) == pytest.approx(fx["output_rms_db"], abs=0.05)
    assert lift_db == pytest.approx(fx["peak_lift_db"], abs=0.05)
