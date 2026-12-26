"""Unit tests for Phase 5 head-tracking inverse rotation and One Euro smoothing."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.engine.head_tracking import (
    HeadPose,
    HeadPoseSmoother,
    OneEuroFilter,
    rotate_soundfield_inverse,
)


def test_turn_head_left_moves_front_source_to_right_ear() -> None:
    """Turning head +90° left puts a front (-Z) source at +X (right ear)."""
    x, y, z = rotate_soundfield_inverse((0.0, 0.0, -2.0), HeadPose(yaw_deg=90.0))
    assert x == pytest.approx(2.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert z == pytest.approx(0.0, abs=1e-6)


def test_turn_head_right_moves_front_source_to_left_ear() -> None:
    """Turning head -90° right puts a front (-Z) source at -X (left ear)."""
    x, y, z = rotate_soundfield_inverse((0.0, 0.0, -2.0), HeadPose(yaw_deg=-90.0))
    assert x == pytest.approx(-2.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert z == pytest.approx(0.0, abs=1e-6)


def test_pitch_up_moves_front_source_downward() -> None:
    """Looking up (+45° pitch) drops a horizon front source below ear level (-Y)."""
    x, y, z = rotate_soundfield_inverse((0.0, 0.0, -2.0), HeadPose(pitch_deg=45.0))
    assert x == pytest.approx(0.0, abs=1e-6)
    assert y < -1.0
    assert z < 0.0


def test_distance_is_preserved_under_arbitrary_rotation() -> None:
    src = np.array([-1.2, 0.7, -1.8])
    out = np.array(
        rotate_soundfield_inverse(src, HeadPose(yaw_deg=37.0, pitch_deg=-18.0, roll_deg=11.0))
    )
    assert np.linalg.norm(out) == pytest.approx(np.linalg.norm(src), abs=1e-6)


def test_one_euro_filter_reduces_jitter_and_tracks_step() -> None:
    rng = np.random.default_rng(seed=7)
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.05)

    # Stationary noisy signal around 0° should have much smaller variance after filtering
    raw_noise = rng.normal(0.0, 2.0, size=120)
    filtered = [filt.filter(float(v), i / 30.0) for i, v in enumerate(raw_noise)]
    assert np.std(filtered[15:]) < np.std(raw_noise[15:]) * 0.65

    # Fast step to 60° should converge swiftly
    t = 120 / 30.0
    val = 0.0
    for step_i in range(30):
        val = filt.filter(60.0, t + step_i / 30.0)
    assert val > 55.0


def test_smoother_calibration_zeroes_neutral_pose() -> None:
    smoother = HeadPoseSmoother()
    smoother.update(HeadPose(yaw_deg=18.0, pitch_deg=-6.0, roll_deg=3.0), 0.0)
    smoother.calibrate()
    centered = smoother.update(HeadPose(yaw_deg=18.0, pitch_deg=-6.0, roll_deg=3.0), 0.033)
    assert centered.yaw_deg == pytest.approx(0.0, abs=1e-6)
    assert centered.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert centered.roll_deg == pytest.approx(0.0, abs=1e-6)
