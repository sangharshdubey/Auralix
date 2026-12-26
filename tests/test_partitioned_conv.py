"""Tests for Gardner (1995) non-uniform partitioned FFT convolution."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from auralix.engine.partitioned_conv import build_gardner_partitions, non_uniform_partitioned_convolve


def test_gardner_partitions_cover_ir_contiguously() -> None:
    ir_len = 25000
    parts = build_gardner_partitions(ir_len, base_block=256)
    assert parts[0] == (0, 256)
    assert parts[1] == (256, 256)
    assert parts[2] == (512, 512)
    assert parts[3] == (1024, 512)
    cursor = 0
    for start, length in parts:
        assert start == cursor
        assert length > 0
        cursor += length
    assert cursor == ir_len


def test_non_uniform_partitioned_convolve_matches_fftconvolve_short_and_long() -> None:
    rng = np.random.default_rng(42)

    # Short IR (single/few partitions)
    sig_short = rng.standard_normal(1234)
    ir_short = rng.standard_normal(317)
    ref_short = fftconvolve(sig_short, ir_short, mode="full")
    got_short = non_uniform_partitioned_convolve(sig_short, ir_short, base_block=256)
    assert got_short.shape == ref_short.shape
    assert np.allclose(got_short, ref_short, atol=1e-9)

    # Long reverb-like IR (many growing Gardner partitions)
    sig_long = rng.standard_normal(18000)
    t = np.arange(22050, dtype=np.float64) / 44100.0
    ir_long = rng.standard_normal(len(t)) * np.exp(-6.0 * t)
    ref_long = fftconvolve(sig_long, ir_long, mode="full")
    got_long = non_uniform_partitioned_convolve(sig_long, ir_long, base_block=512)
    assert got_long.shape == ref_long.shape
    assert np.allclose(got_long, ref_long, atol=1e-9)


def test_non_uniform_partitioned_convolve_empty_inputs() -> None:
    assert non_uniform_partitioned_convolve(np.zeros(0), np.ones(10)).size == 0
    assert non_uniform_partitioned_convolve(np.ones(10), np.zeros(0)).size == 0
