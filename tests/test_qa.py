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
