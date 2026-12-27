"""Commit 3 pytest suite: simple objective QA report and honest limits."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.qa import (
    build_qa_report,
    compute_iacc,
    compute_mono_fold_down_loss_db,
    compute_stem_reconstruction_snr_db,
    format_qa_markdown,
    measure_true_peak_8x_kaiser_dbtp,
)

SR = 44100


def test_mono_and_antiphase_fold_down_and_iacc() -> None:
    t = np.arange(SR, dtype=np.float64) / SR
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    mono_st = np.stack([sig, sig], axis=1)
    anti_st = np.stack([sig, -sig], axis=1)

    assert compute_mono_fold_down_loss_db(mono_st) == pytest.approx(0.0, abs=1e-6)
    assert compute_iacc(mono_st, SR) == pytest.approx(1.0, abs=1e-4)

    # Anti-phase stereo cancels completely in mono
    assert compute_mono_fold_down_loss_db(anti_st) < -60.0

    # Uncorrelated stereo noise has low IACC and ~ -3 dB mono fold-down loss
    rng = np.random.default_rng(42)
    noise_st = 0.1 * rng.standard_normal((SR, 2))
    assert -4.0 < compute_mono_fold_down_loss_db(noise_st) < -2.0
    assert compute_iacc(noise_st, SR) < 0.15


def test_true_peak_8x_kaiser_and_reconstruction_snr() -> None:
    t = np.arange(SR, dtype=np.float64) / SR
    # Classic fs/4 inter-sample peak at +3 dB above sample peak
    isp = 0.5 * np.sin(2.0 * np.pi * (SR / 4.0) * t + np.pi / 4.0)
    sample_peak_db = 20.0 * np.log10(np.max(np.abs(isp)))
    tp_db = measure_true_peak_8x_kaiser_dbtp(np.stack([isp, isp], axis=1))
    assert tp_db > sample_peak_db + 2.5

    orig = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 330 * t)], axis=1)
    stems = {"a": orig * 0.4, "b": orig * 0.6}
    assert compute_stem_reconstruction_snr_db(orig, stems) > 110.0


def test_build_qa_report_and_markdown_has_mono_diff_and_limits() -> None:
    t = np.arange(SR * 2, dtype=np.float64) / SR
    orig = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    rend = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), -0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    stems = {"a": orig * 0.5, "b": orig * 0.5}

    report = build_qa_report(
        original=orig,
        rendered=rend,
        sample_rate=SR,
        audio_name="synth.wav",
        preset="headphones",
        processing_time_s=0.5,
        stems=stems,
    )
    assert report.lufs_delta_lu == pytest.approx(0.0, abs=0.2)
    assert report.mono_fold_down.original_loss_db == pytest.approx(0.0, abs=1e-4)
    assert report.mono_fold_down.render_loss_db < -60.0
    assert report.mono_fold_down.diff_db == pytest.approx(
        report.mono_fold_down.render_loss_db - report.mono_fold_down.original_loss_db, abs=0.05
    )
    assert report.reconstruction_snr_db is not None and report.reconstruction_snr_db > 110.0
    assert report.real_time_factor == pytest.approx(0.25, abs=1e-3)

    md = format_qa_markdown(report)
    assert "What Each Result Can and Can't Prove" in md
    assert "Mono Fold-Down Loss (dB)" in md
    assert "IACC" in md
    assert "True Peak" in md
    assert "Reconstruction SNR" in md
    assert "Processing Time / RTF" in md


def test_qa_cli_resamples_48khz_original_to_stem_rate(tmp_path) -> None:
    """QA CLI resamples a 48 kHz original to 44.1 kHz stems instead of failing or mismatching lengths."""
    import json
    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    from auralix.engine.scene import AudioObject, AuralixScene, OutputTuningConfig, RoomConfig
    from auralix.qa import main as qa_main

    t48 = np.arange(int(48000 * 1.2), dtype=np.float64) / 48000.0
    orig48 = np.stack([0.2 * np.sin(2 * np.pi * 440 * t48), 0.2 * np.sin(2 * np.pi * 550 * t48)], axis=1)
    audio_path = tmp_path / "orig48.wav"
    sf.write(str(audio_path), orig48, 48000, subtype="FLOAT")

    g = gcd(48000, 44100)
    orig44 = resample_poly(orig48, 44100 // g, 48000 // g, axis=0)
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    sf.write(str(stems_dir / "lead.wav"), orig44, 44100, subtype="FLOAT")

    scene = AuralixScene(
        name="QA 48k",
        sample_rate=44100,
        spatial_amount=0.0,
        room=RoomConfig(enabled=False),
        output_tuning=OutputTuningConfig(preset="speakers", eq_bypass=True, include_eq_in_export=False),
        objects=[AudioObject(id="lead", name="Lead", position={"x": 0.0, "y": 0.0, "z": -1.0})],
    )
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(scene.model_dump_json(), encoding="utf-8")
    json_out = tmp_path / "report.json"

    qa_main([str(audio_path), "--scene", str(scene_path), "--stems-dir", str(stems_dir), "--json-out", str(json_out)])
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["sample_rate"] == 44100
    assert data["reconstruction_snr_db"] > 100.0


def test_hot_master_never_pushed_into_limiter_and_qa_lowers_original() -> None:
    """Hot master (+1.5 dBTP) keeps -1 dBTP ceiling without boosting into limiter; QA lowers Original."""
    from auralix.engine.output_tuning import render_scene_for_output
    from auralix.engine.renderer import RendererConfig
    from auralix.engine.scene import AudioObject, AuralixScene, OutputTuningConfig, RoomConfig

    t = np.arange(SR * 2, dtype=np.float64) / SR
    # Very hot stereo track (+1.5 dBTP, ~ -4.5 LUFS)
    hot = np.stack(
        [1.18 * np.sin(2 * np.pi * 440 * t), 1.18 * np.sin(2 * np.pi * 550 * t)], axis=1
    )
    scene = AuralixScene(
        name="Hot Master",
        sample_rate=SR,
        spatial_amount=0.0,
        loudness_mode="match",
        room=RoomConfig(enabled=False),
        output_tuning=OutputTuningConfig(preset="speakers", eq_bypass=True, include_eq_in_export=False),
        objects=[AudioObject(id="lead", name="Lead", position={"x": 0.0, "y": 0.0, "z": -1.0})],
    )
    cfg = RendererConfig(
        sample_rate=SR, normalize_output=True, loudness_match=True, true_peak_limit_dbtp=-1.0
    )
    rendered = render_scene_for_output(
        scene=scene, sources={"lead": hot}, hrtf=None, config=cfg, reference_stereo=hot
    )
    rep = build_qa_report(hot, rendered, SR, audio_name="hot.wav", preset="speakers")

    # Render stays strictly at/below -1.0 dBTP (8x Kaiser) and raw figures are kept honestly
    assert rep.render_true_peak_dbtp <= -0.99
    assert rep.original_true_peak_dbtp > 1.0
    assert rep.original_lufs > rep.render_lufs + 1.5
    # Matched A/B lowers the Original (never boosts the render) so matched delta is ~0.00 LU
    assert rep.original_match_trim_db < -1.5
    assert rep.render_match_trim_db == pytest.approx(0.0, abs=1e-6)
    assert rep.matched_lufs_delta_lu == pytest.approx(0.0, abs=0.05)

    md = format_qa_markdown(rep)
    assert "Integrated Loudness — Raw (LUFS)" in md
    assert "Integrated Loudness — Matched A/B (LUFS)" in md
