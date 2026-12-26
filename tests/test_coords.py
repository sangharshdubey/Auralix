"""Unit tests for Auralix's final right-handed listener-centric coordinate frame.

Convention:
    -Z = forward (az   0°, el   0°)
    -X = left    (az +90°, el   0°)
    +X = right   (az -90°, el   0°)
    +Y = up      (         el +90°)
"""

from __future__ import annotations

import pytest

from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian


@pytest.mark.parametrize(
    ("x", "y", "z", "exp_az", "exp_el", "exp_d"),
    [
        (0.0, 0.0, -2.0, 0.0, 0.0, 2.0),       # Front (-Z)
        (-2.0, 0.0, 0.0, 90.0, 0.0, 2.0),      # Left (-X)
        (2.0, 0.0, 0.0, -90.0, 0.0, 2.0),      # Right (+X)
        (0.0, 2.0, 0.0, 0.0, 90.0, 2.0),       # Directly above (+Y)
        (0.0, -2.0, 0.0, 0.0, -90.0, 2.0),     # Directly below (-Y)
        (0.0, 0.0, 2.0, 180.0, 0.0, 2.0),      # Directly behind (+Z)
    ],
)
def test_cartesian_to_spherical_cardinal_axes(
    x: float, y: float, z: float, exp_az: float, exp_el: float, exp_d: float
) -> None:
    sph = cartesian_to_spherical(x, y, z)
    assert sph.azimuth_deg == pytest.approx(exp_az, abs=1e-6)
    assert sph.elevation_deg == pytest.approx(exp_el, abs=1e-6)
    assert sph.distance_m == pytest.approx(exp_d, abs=1e-6)


@pytest.mark.parametrize(
    ("az", "el", "d"),
    [
        (0.0, 0.0, 1.5),
        (90.0, 0.0, 2.0),
        (-90.0, 0.0, 2.5),
        (45.0, 20.0, 3.0),
        (-135.0, -15.0, 1.8),
        (180.0, 0.0, 4.0),
    ],
)
def test_spherical_cartesian_round_trip(az: float, el: float, d: float) -> None:
    x, y, z = spherical_to_cartesian(az, el, d)
    sph = cartesian_to_spherical(x, y, z)
    assert sph.azimuth_deg == pytest.approx(az, abs=1e-6)
    assert sph.elevation_deg == pytest.approx(el, abs=1e-6)
    assert sph.distance_m == pytest.approx(d, abs=1e-6)


def test_origin_returns_zero_distance() -> None:
    sph = cartesian_to_spherical(0.0, 0.0, 0.0)
    assert sph.distance_m == 0.0
