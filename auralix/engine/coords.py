"""Coordinate conversion math for Auralix.

Final Auralix Coordinate Convention (right-handed, listener-centric, ISO acoustic):
    - Listener sits at the origin (0, 0, 0) looking along the -Z axis.
    - -Z  = forward  (azimuth =   0°, elevation =   0°)
    - -X  = left     (azimuth = +90°, elevation =   0°)
    - +X  = right    (azimuth = -90°, elevation =   0°)
    - +Y  = up       (elevation = +90°)

Why this convention?
    1. It matches Three.js and Web Audio PannerNode directly (right-handed, -Z forward,
       +X right, +Y up), so 3D visuals and live browser audio agree without axis flips.
    2. It matches SOFA SimpleFreeFieldHRIR directly (0° front, +90° left, -90°/270° right,
       +90° elevation up), so HRTF lookup uses the angles straight out of ``atan2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SphericalCoords:
    """Listener-relative spherical coordinates.

    Attributes:
        azimuth_deg: Horizontal angle in degrees in [-180, 180].
                     0° = front (-Z), +90° = left (-X), -90° = right (+X), ±180° = back (+Z).
        elevation_deg: Vertical angle in degrees in [-90, 90].
                       0° = ear-level horizon, +90° = directly overhead (+Y).
        distance_m: Euclidean distance from listener in meters (>= 0).
    """

    azimuth_deg: float
    elevation_deg: float
    distance_m: float


def cartesian_to_spherical(x: float, y: float, z: float) -> SphericalCoords:
    """Convert Auralix Cartesian (x, y, z) to spherical (azimuth, elevation, distance).

    Math in plain language:
        - Distance is the straight-line length from the origin:
            d = sqrt(x^2 + y^2 + z^2)
        - Horizontal distance on the floor plane (ignoring height y):
            horiz = sqrt(x^2 + z^2)
        - Azimuth measures the angle from forward (-Z) turning left toward (-X):
            azimuth = atan2(-x, -z)
          Checking key points:
            ( 0, 0, -1) -> atan2( 0,  1) =   0° (front)
            (-1, 0,  0) -> atan2( 1,  0) = +90° (left)
            (+1, 0,  0) -> atan2(-1,  0) = -90° (right)
            ( 0, 0, +1) -> atan2( 0, -1) = 180° (back)
        - Elevation measures the angle above or below the horizon:
            elevation = atan2(y, horiz)
    """
    distance = math.sqrt(x * x + y * y + z * z)
    if distance == 0.0:
        return SphericalCoords(azimuth_deg=0.0, elevation_deg=0.0, distance_m=0.0)

    horiz = math.hypot(x, z)
    if horiz < 1e-12:
        # At the zenith/nadir pole azimuth is undefined; canonicalize to 0°.
        az_deg = 0.0
    else:
        az_deg = math.degrees(math.atan2(-x, -z))
        # Avoid IEEE-754 signed-zero returning -180° instead of +180° directly behind
        if abs(az_deg + 180.0) < 1e-12:
            az_deg = 180.0
        elif az_deg == 0.0:
            az_deg = 0.0
    el_deg = math.degrees(math.atan2(y, horiz))
    if el_deg == 0.0:
        el_deg = 0.0
    return SphericalCoords(azimuth_deg=az_deg, elevation_deg=el_deg, distance_m=distance)


def spherical_to_cartesian(
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
) -> tuple[float, float, float]:
    """Convert (azimuth_deg, elevation_deg, distance_m) back to Auralix (x, y, z).

    Math in plain language:
        - First find how far the source projects onto the floor plane:
            horiz = d * cos(elevation)
        - Height is simply the vertical sine component:
            y = d * sin(elevation)
        - Because -Z is forward and -X is left:
            x = -horiz * sin(azimuth)
            z = -horiz * cos(azimuth)
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    horiz = distance_m * math.cos(el)
    x = -horiz * math.sin(az)
    y = distance_m * math.sin(el)
    z = -horiz * math.cos(az)
    return (x, y, z)


def spherical_to_unit_vector(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Convert listener-relative spherical angles to a unit direction vector (x, y, z).

    Using unit vectors on the sphere avoids wrap-around bugs near ±180° azimuth
    when searching for nearest HRTF measurement points with a KD-tree.
    """
    x, y, z = spherical_to_cartesian(azimuth_deg, elevation_deg, 1.0)
    vec = np.array([x, y, z], dtype=np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else np.array([0.0, 0.0, -1.0], dtype=np.float64)


def sofa_spherical_to_unit_vectors(azimuth_deg: np.ndarray, elevation_deg: np.ndarray) -> np.ndarray:
    """Vectorized conversion of SOFA azimuth/elevation arrays (degrees) to unit vectors.

    Matches Auralix's coordinate frame directly (0° front = -Z, +90° left = -X, +90° up = +Y).
    """
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    cos_el = np.cos(el)
    x = -cos_el * np.sin(az)
    y = np.sin(el)
    z = -cos_el * np.cos(az)
    return np.stack([x, y, z], axis=-1).astype(np.float64)
