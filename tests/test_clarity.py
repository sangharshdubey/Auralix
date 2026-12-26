"""Pytest suite verifying all Clarity Pass DSP upgrades and measurable targets."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.config import load_config
from auralix.engine.clarity import (
    analyze_clarity_metrics,
    linkwitz_riley_crossover,
    match_loudness,
    measure_lufs,
    true_peak_dbtp,
    true_peak_limit,
)
from auralix.engine.filters import air_absorption_cutoff_hz
from auralix.engine.hrtf import apply_diffuse_field_eq, load_hrtf
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, RoomConfig, Vec3


def test_lr4_crossover_sums_flat() -> None:
    sr = 44100
    rng = np.random.default_rng(1)
    sig = rng.standard_normal((sr, 2)) * 0.2
    low, high = linkwitz_riley_crossover(sig, sr, crossover_hz=150.0)
    assert np.allclose(low + high, sig, atol=1e-6)


def test_true_peak_limiter_caps_at_minus_1_dbtp() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    hot = np.stack([1.8 * np.sin(2 * np.pi * 440 * t), 1.8 * np.sin(2 * np.pi * 660 * t)], axis=1)
    limited = true_peak_limit(hot, target_dbtp=-1.0, sample_rate=sr)
    assert true_peak_dbtp(limited) <= -0.95


def test_diffuse_field_eq_flattens_kemar_average_response() -> None:
    cfg = load_config()
    raw = load_hrtf(cfg.default_hrtf_path, target_sr=44100, diffuse_field_eq=False)
    eq_l, eq_r = apply_diffuse_field_eq(raw.ir_left, raw.ir_right, 44100, high_shelf_db=0.0)

    def _df_std_db(ir_l: np.ndarray, ir_r: np.ndarray) -> float:
        n_fft = 1024
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / 44100.0)
        sl = np.fft.rfft(ir_l, n=n_fft, axis=-1)
        sr = np.fft.rfft(ir_r, n=n_fft, axis=-1)
        mag = np.sqrt(0.5 * (np.mean(np.abs(sl) ** 2, axis=0) + np.mean(np.abs(sr) ** 2, axis=0)))
        band = (freqs >= 200.0) & (freqs <= 14000.0)
        return float(np.std(20.0 * np.log10(np.maximum(mag[band], 1e-12))))

    assert _df_std_db(eq_l, eq_r) < _df_std_db(raw.ir_left, raw.ir_right) * 0.75


def test_air_absorption_only_acts_beyond_4m() -> None:
    assert air_absorption_cutoff_hz(1.5, reference_distance_m=4.0) == pytest.approx(20000.0)
    assert air_absorption_cutoff_hz(4.0, reference_distance_m=4.0) == pytest.approx(20000.0)
    assert air_absorption_cutoff_hz(10.0, reference_distance_m=4.0) < 20000.0
    assert air_absorption_cutoff_hz(18.0, reference_distance_m=4.0) == pytest.approx(7500.0)


def test_clarity_pass_centroid_and_loudness_match_original() -> None:
    """Clarity Pass render must stay within 1 LU and within 25% spectral centroid of original."""
    cfg = load_config()
    sr = 44100
    rng = np.random.default_rng(77)
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Realistic broadband music-like stereo mix
    vocal_like = np.stack([0.18 * np.sin(2 * np.pi * 880 * t) + 0.08 * rng.standard_normal(len(t))] * 2, axis=1)
    wide_synth = np.stack(
        [
            0.12 * np.sin(2 * np.pi * 1500 * t) + 0.06 * rng.standard_normal(len(t)),
            0.12 * np.sin(2 * np.pi * 2200 * t) + 0.06 * rng.standard_normal(len(t)),
        ],
        axis=1,
    )
    orig = vocal_like + wide_synth

    hrtf_eq = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=True, high_shelf_db=1.0)
    scene = AuralixScene(
        name="Clarity Test",
        spatial_amount=0.7,
        room=RoomConfig(enabled=False, wet_mix=0.10),
        objects=[
            AudioObject(id="vocals", name="Vocals", position=Vec3(x=0.0, y=0.25, z=-1.6), size=0.18),
            AudioObject(id="synth", name="Synth", position=Vec3(x=-1.4, y=0.3, z=-1.2), size=0.55),
        ],
    )
    ren = BinauralRenderer(
        hrtf=hrtf_eq,
        config=RendererConfig(
            sample_rate=sr,
            lf_bypass_enabled=True,
            lf_crossover_hz=150.0,
            preserve_stereo=True,
            loudness_match=True,
            true_peak_limit_dbtp=-1.0,
        ),
    )
    rendered = ren.render_scene(scene, {"vocals": vocal_like, "synth": wide_synth}, reference_stereo=orig)

    m_orig = analyze_clarity_metrics(orig, sr)
    m_ren = analyze_clarity_metrics(rendered[: len(orig)], sr)

    assert abs(m_ren.lufs - m_orig.lufs) <= 1.0, f"LUFS mismatch: {m_ren.lufs} vs {m_orig.lufs}"
    centroid_rel_diff = abs(m_ren.spectral_centroid_hz - m_orig.spectral_centroid_hz) / max(1.0, m_orig.spectral_centroid_hz)
    assert centroid_rel_diff < 0.25, (
        f"Spectral centroid shifted too far: {m_ren.spectral_centroid_hz} Hz vs {m_orig.spectral_centroid_hz} Hz"
    )
    assert m_ren.true_peak_dbtp <= -0.95


def test_stereo_preservation_keeps_width_over_mono_collapse() -> None:
    cfg = load_config()
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    # Wide antiphase stereo stem
    sig = np.stack([0.25 * np.sin(2 * np.pi * 1200 * t), 0.25 * np.sin(2 * np.pi * 1800 * t)], axis=1)
    obj = AudioObject(id="synth", name="Synth", position=Vec3(x=0.0, y=0.0, z=-1.8), size=0.2)
    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=True)

    r_mono = BinauralRenderer(hrtf, RendererConfig(sample_rate=sr, preserve_stereo=False, normalize_output=False))
    r_wide = BinauralRenderer(hrtf, RendererConfig(sample_rate=sr, preserve_stereo=True, normalize_output=False))

    out_mono = r_mono.render_object(sig, obj)
    out_wide = r_wide.render_object(sig, obj)

    def _side_ratio(x: np.ndarray) -> float:
        m = np.sqrt(np.mean(((x[:, 0] + x[:, 1]) * 0.5) ** 2))
        s = np.sqrt(np.mean(((x[:, 0] - x[:, 1]) * 0.5) ** 2))
        return float(s / (m + s + 1e-12))

    assert _side_ratio(out_wide) > _side_ratio(out_mono) * 2.0


def test_room_default_wet_mix_is_0_10_and_spatial_amount_zero_matches_original() -> None:
    assert RoomConfig().wet_mix == pytest.approx(0.10)
    assert AuralixScene().spatial_amount == pytest.approx(0.7)

    cfg = load_config()
    sr = 44100
    rng = np.random.default_rng(5)
    orig = rng.standard_normal((sr, 2)) * 0.15
    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr)
    scene = AuralixScene(
        spatial_amount=0.0,
        objects=[AudioObject(id="s", name="S", position=Vec3(x=-1.5, y=0.0, z=0.0))],
    )
    ren = BinauralRenderer(hrtf, RendererConfig(sample_rate=sr, normalize_output=False, loudness_match=False))
    blended = ren.render_scene(scene, {"s": orig}, reference_stereo=orig)
    assert np.allclose(blended[: len(orig)], orig, atol=1e-6)
    assert abs(measure_lufs(match_loudness(orig * 0.25, orig, sr), sr) - measure_lufs(orig, sr)) < 1.0
