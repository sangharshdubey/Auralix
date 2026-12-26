"""Core DSP engine for Auralix."""

from auralix.engine.coords import (
    SphericalCoords,
    cartesian_to_spherical,
    spherical_to_cartesian,
    spherical_to_unit_vector,
)
from auralix.engine.filters import (
    air_absorption_cutoff_hz,
    apply_air_absorption,
    distance_attenuation_gain,
    normalize_peak,
)
from auralix.engine.hrtf import HrtfDataset, load_hrtf
from auralix.engine.renderer import BinauralRenderer, render_scene
from auralix.engine.scene import AudioObject, AuralixScene, RoomConfig, Vec3

__all__ = [
    "AudioObject",
    "AuralixScene",
    "BinauralRenderer",
    "HrtfDataset",
    "RoomConfig",
    "SphericalCoords",
    "Vec3",
    "air_absorption_cutoff_hz",
    "apply_air_absorption",
    "cartesian_to_spherical",
    "distance_attenuation_gain",
    "load_hrtf",
    "normalize_peak",
    "render_scene",
    "spherical_to_cartesian",
    "spherical_to_unit_vector",
]
