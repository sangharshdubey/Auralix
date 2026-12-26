"""Intelligent 3D placement for named instrument objects (no 'Other' stem).

Role-based staging anchors (Auralix frame: -Z front, -X left/+az, +X right/-az, +Y up):
    - vocals     : front center, slightly elevated
    - drums      : wide and low in front
    - bass       : center, low
    - guitar     : left or right side at ~40° to 60° (alternates if two exist)
    - piano/keys : slightly left or right of front, mid distance
    - strings /
      pads/synth : wide arc around and behind the listener, higher elevation
    - high perc. : sides (±78°)
    - ambience   : surrounding, low gain, larger size

Every position is then nudged by stereo width and spectral centroid from ``analyzer.py``.
Every object carries stable ``id``, display ``name``, ``label``, ``confidence``, ``role``,
and hardware-harmonious ``color``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from auralix.ai.analyzer import StemMetrics, analyze_stems
from auralix.engine.coords import spherical_to_cartesian
from auralix.engine.scene import AudioObject, AuralixScene, RoomConfig, Vec3


@dataclass(frozen=True)
class _RoleAnchor:
    default_name: str
    azimuth_deg: float
    elevation_deg: float
    distance_m: float
    base_size: float
    base_gain: float
    color: str
    width_dist_scale: float
    width_size_scale: float
    brightness_el_scale: float
    lr_az_scale: float


# Cohesive hardware/studio palette (Amber primary for vocals; warm copper/slate/sage/stone accents)
_ROLE_ANCHORS: dict[str, _RoleAnchor] = {
    "vocals": _RoleAnchor(
        default_name="Vocals",
        azimuth_deg=0.0,
        elevation_deg=12.0,
        distance_m=1.60,
        base_size=0.18,
        base_gain=1.08,
        color="#FFB347",
        width_dist_scale=0.35,
        width_size_scale=0.40,
        brightness_el_scale=10.0,
        lr_az_scale=16.0,
    ),
    "drums": _RoleAnchor(
        default_name="Drums",
        azimuth_deg=0.0,
        elevation_deg=-12.0,
        distance_m=1.90,
        base_size=0.66,
        base_gain=1.00,
        color="#E08B55",
        width_dist_scale=0.35,
        width_size_scale=0.30,
        brightness_el_scale=6.0,
        lr_az_scale=18.0,
    ),
    "bass": _RoleAnchor(
        default_name="Bass",
        azimuth_deg=0.0,
        elevation_deg=-20.0,
        distance_m=1.35,
        base_size=0.10,
        base_gain=0.92,
        color="#7FA3B8",
        width_dist_scale=0.12,
        width_size_scale=0.16,
        brightness_el_scale=4.0,
        lr_az_scale=8.0,
    ),
    "guitar": _RoleAnchor(
        default_name="Guitar",
        azimuth_deg=50.0,  # alternates +50° (left) / -50° (right) if multiple guitars
        elevation_deg=4.0,
        distance_m=1.80,
        base_size=0.30,
        base_gain=0.98,
        color="#D49B6A",
        width_dist_scale=0.35,
        width_size_scale=0.35,
        brightness_el_scale=8.0,
        lr_az_scale=12.0,
    ),
    "piano": _RoleAnchor(
        default_name="Piano",
        azimuth_deg=-26.0,  # slightly right of front (or alternates left)
        elevation_deg=2.0,
        distance_m=1.75,
        base_size=0.38,
        base_gain=0.96,
        color="#9CB4A8",
        width_dist_scale=0.30,
        width_size_scale=0.32,
        brightness_el_scale=8.0,
        lr_az_scale=14.0,
    ),
    "strings": _RoleAnchor(
        default_name="Strings",
        azimuth_deg=-125.0,  # wide arc around & behind listener
        elevation_deg=18.0,
        distance_m=2.25,
        base_size=0.76,
        base_gain=0.90,
        color="#B8B2A6",
        width_dist_scale=0.45,
        width_size_scale=0.20,
        brightness_el_scale=12.0,
        lr_az_scale=24.0,
    ),
    "synth": _RoleAnchor(
        default_name="Synth layer",
        azimuth_deg=125.0,  # opposite rear-wide arc from strings
        elevation_deg=15.0,
        distance_m=2.20,
        base_size=0.72,
        base_gain=0.92,
        color="#A6AEBF",
        width_dist_scale=0.45,
        width_size_scale=0.22,
        brightness_el_scale=12.0,
        lr_az_scale=25.0,
    ),
    "percussion": _RoleAnchor(
        default_name="High percussion",
        azimuth_deg=-78.0,  # side staging
        elevation_deg=4.0,
        distance_m=1.80,
        base_size=0.42,
        base_gain=0.88,
        color="#C9A87C",
        width_dist_scale=0.30,
        width_size_scale=0.25,
        brightness_el_scale=8.0,
        lr_az_scale=18.0,
    ),
    "ambience": _RoleAnchor(
        default_name="Ambience",
        azimuth_deg=180.0,
        elevation_deg=22.0,
        distance_m=2.65,
        base_size=0.95,
        base_gain=0.58,
        color="#7C7A85",
        width_dist_scale=0.40,
        width_size_scale=0.05,
        brightness_el_scale=8.0,
        lr_az_scale=15.0,
    ),
}

_SYNTH_ARC_ANGLES = (122.0, -122.0, 148.0, -148.0)


def _infer_role(obj_id: str, explicit_role: str | None = None) -> str:
    if explicit_role and explicit_role in _ROLE_ANCHORS:
        return explicit_role
    low = obj_id.lower()
    if "vocal" in low or "choir" in low:
        return "vocals"
    if "drum" in low or "kick" in low or "snare" in low:
        return "drums"
    if "bass" in low:
        return "bass"
    if "guitar" in low:
        return "guitar"
    if "piano" in low or "key" in low or "organ" in low:
        return "piano"
    if "string" in low or "cello" in low or "shimmer" in low:
        return "strings"
    if "perc" in low or "cymbal" in low or "hat" in low:
        return "percussion"
    if "ambien" in low:
        return "ambience"
    return "synth"


def _brightness_factor(centroid_hz: float) -> float:
    """Normalize spectral centroid into [-1, +1] around 1,800 Hz (log scale)."""
    if centroid_hz <= 20.0:
        return 0.0
    raw = (np.log2(centroid_hz) - np.log2(1800.0)) / 2.2
    return float(np.clip(raw, -1.0, 1.0))


def _sanitize_display_name(raw: str, role: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned.lower() == "other":
        return _ROLE_ANCHORS.get(role, _ROLE_ANCHORS["synth"]).default_name
    return cleaned


def place_stems(
    metrics_by_stem: Mapping[str, StemMetrics],
    scene_name: str = "AI Upmix Scene",
    sample_rate: int = 44100,
    object_metadata: Mapping[str, dict[str, Any]] | None = None,
) -> AuralixScene:
    """Generate an ``AuralixScene`` from analyzed per-object acoustic metrics."""
    objects: list[AudioObject] = []
    role_counts: dict[str, int] = {}

    for obj_id, m in metrics_by_stem.items():
        if obj_id.lower() == "other":
            # Never emit a stem named "Other"
            obj_id = "ambience"
        meta = (object_metadata or {}).get(obj_id, {})
        role = _infer_role(obj_id, meta.get("role"))
        anchor = _ROLE_ANCHORS[role]

        idx_in_role = role_counts.get(role, 0)
        role_counts[role] = idx_in_role + 1

        # Alternate left/right staging when multiple instruments share a role
        base_az = anchor.azimuth_deg
        if role == "guitar":
            # Alternate between +50° (left) and -50° (right)
            base_az = 50.0 if idx_in_role % 2 == 0 else -50.0
        elif role == "piano":
            base_az = -26.0 if idx_in_role % 2 == 0 else 26.0
        elif role == "percussion":
            base_az = -78.0 if idx_in_role % 2 == 0 else 78.0
        elif role in ("strings", "synth"):
            arc_idx = (role_counts.get("strings", 0) + role_counts.get("synth", 0) - 1) % len(_SYNTH_ARC_ANGLES)
            base_az = _SYNTH_ARC_ANGLES[arc_idx]

        # Nudge azimuth gently using original L/R energy balance
        az_deg = base_az - m.lr_balance * anchor.lr_az_scale
        az_deg = ((az_deg + 180.0) % 360.0) - 180.0
        if abs(az_deg + 180.0) < 1e-6:
            az_deg = 180.0

        # Brighter spectral content elevates slightly; darker low-end energy sits lower
        brightness = _brightness_factor(m.spectral_centroid_hz)
        el_deg = float(np.clip(anchor.elevation_deg + brightness * anchor.brightness_el_scale, -45.0, 55.0))

        # Wider stereo content pushes outward and increases apparent spread
        distance_m = float(np.clip(anchor.distance_m + m.stereo_width * anchor.width_dist_scale, 0.9, 4.0))
        size = float(np.clip(anchor.base_size + m.stereo_width * anchor.width_size_scale, 0.0, 1.0))

        # Gentle gain trim so quieter objects remain audible (keep ambience intentionally low)
        if role == "ambience":
            gain = round(anchor.base_gain, 3)
        else:
            energy_trim = float(np.clip(0.92 + 0.30 * (0.20 - m.relative_energy), 0.78, 1.15))
            gain = round(anchor.base_gain * energy_trim, 3)

        display_name = _sanitize_display_name(str(meta.get("name") or meta.get("label") or ""), role)
        label = _sanitize_display_name(str(meta.get("label") or display_name), role)
        confidence = float(np.clip(float(meta.get("confidence", 1.0)), 0.0, 1.0))

        x, y, z = spherical_to_cartesian(az_deg, el_deg, distance_m)
        objects.append(
            AudioObject(
                id=obj_id,
                name=display_name,
                label=label,
                confidence=round(confidence, 3),
                role=role,
                position=Vec3(x=round(x, 4), y=round(y, 4), z=round(z, 4)),
                gain=gain,
                size=round(size, 3),
                color=str(meta.get("color") or anchor.color),
            )
        )

    return AuralixScene(
        name=scene_name,
        hrtf="mit_kemar",
        sample_rate=sample_rate,
        spatial_amount=0.7,
        room=RoomConfig(enabled=False, size=0.45, damping=0.5, wet_mix=0.10),
        objects=objects,
    )


def generate_initial_scene(
    stems: Mapping[str, np.ndarray | Path],
    scene_name: str = "AI Upmix Scene",
    sample_rate: int = 44100,
    object_metadata: Mapping[str, dict[str, Any]] | None = None,
) -> tuple[AuralixScene, dict[str, StemMetrics]]:
    """Analyze separated objects and return both the initial ``AuralixScene`` and metrics."""
    metrics = analyze_stems(stems, sample_rate=sample_rate)
    scene = place_stems(
        metrics,
        scene_name=scene_name,
        sample_rate=sample_rate,
        object_metadata=object_metadata,
    )
    return scene, metrics
