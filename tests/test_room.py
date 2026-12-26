"""Unit tests for Phase 6 room simulation (early reflections + damped reverb)."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.engine.room import apply_room_simulation, synthesize_room_ir
from auralix.engine.scene import RoomConfig


def test_room_disabled_or_zero_wet_returns_dry_unchanged() -> None:
    dry = np.random.default_rng(1).normal(0, 0.1, size=(4410, 2))
    assert np.array_equal(apply_room_simulation(dry, 44100, RoomConfig(enabled=False, wet_mix=0.5)), dry)
    assert np.array_equal(apply_room_simulation(dry, 44100, RoomConfig(enabled=True, wet_mix=0.0)), dry)


def test_larger_room_produces_longer_ir_tail() -> None:
    ir_small = synthesize_room_ir(44100, RoomConfig(enabled=True, size=0.1, damping=0.5, wet_mix=0.3))
    ir_large = synthesize_room_ir(44100, RoomConfig(enabled=True, size=0.9, damping=0.5, wet_mix=0.3))
    assert ir_large.shape[0] > ir_small.shape[0] * 3
    assert ir_large.shape[1] == 2


def test_higher_damping_reduces_high_frequency_tail_energy() -> None:
    sr = 44100
    ir_bright = synthesize_room_ir(sr, RoomConfig(enabled=True, size=0.6, damping=0.1, wet_mix=0.3))
    ir_dark = synthesize_room_ir(sr, RoomConfig(enabled=True, size=0.6, damping=0.9, wet_mix=0.3))

    def hf_ratio(sig: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(sig[:, 0]))
        freqs = np.fft.rfftfreq(len(sig[:, 0]), d=1.0 / sr)
        return float(np.sum(spec[freqs > 4000]) / (np.sum(spec) + 1e-12))

    assert hf_ratio(ir_dark) < hf_ratio(ir_bright)


def test_apply_room_adds_tail_and_preserves_stereo_energy() -> None:
    sr = 44100
    impulse = np.zeros((sr // 10, 2), dtype=np.float64)
    impulse[0, :] = 0.5
    wet = apply_room_simulation(impulse, sr, RoomConfig(enabled=True, size=0.5, damping=0.4, wet_mix=0.35))
    assert wet.shape[0] > impulse.shape[0]
    assert np.max(np.abs(wet[100:, :])) > 1e-4
    # Tail energy should decay over time
    mid = wet.shape[0] // 2
    assert float(np.mean(wet[mid:, :] ** 2)) < float(np.mean(wet[100:mid, :] ** 2))


def test_room_ir_is_l2_energy_normalized_across_room_sizes() -> None:
    """Guard against the sqrt(N) mean-RMS bug that boosted reverb by ~+25 dB."""
    for size in (0.1, 0.45, 0.9):
        ir = synthesize_room_ir(44100, RoomConfig(enabled=True, size=size, damping=0.5, wet_mix=0.2))
        l2_per_ch = np.sqrt(np.sum(ir * ir, axis=0))
        assert float(np.mean(l2_per_ch)) == pytest.approx(1.0, abs=0.05)
        assert np.all(l2_per_ch < 1.3)
