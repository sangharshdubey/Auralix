"""Content-adaptive spatial modes: Music, Film, and Podcast.

Auto-detects the most suitable mode from stem energy ratios and PANNs AudioSet
labels, and configures bed/object assignments, restrained height limits (to
avoid height fatigue), per-object distance zones (Off/Near/Mid/Far), divergence,
dialogue enhancement, and room wet mix.
"""

from __future__ import annotations

from typing import Any, Mapping

from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.scene import AudioObject, AuralixScene, ContentMode, DistanceZone, RoomConfig, Vec3

# Default per-object distance zones inspired by headphone binaural mixing best practices
_ROLE_DISTANCE_ZONES: dict[str, DistanceZone] = {
    "bass": "off",        # keep sub/bass punchy & direct
    "vocals": "near",     # intimate, clear lead vocal / speech
    "drums": "mid",
    "guitar": "mid",
    "piano": "mid",
    "percussion": "mid",
    "synth": "far",
    "strings": "far",
    "ambience": "far",
}


def detect_content_mode(
    metrics_by_id: Mapping[str, Mapping[str, Any] | Any],
    object_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> ContentMode:
    """Heuristically classify audio as ``podcast``, ``film``, or ``music``."""
    meta = object_metadata or {}
    vocal_energy = 0.0
    music_energy = 0.0
    has_spoken_label = False

    for obj_id, m in metrics_by_id.items():
        rel = float(m.get("relative_energy", 0.0) if isinstance(m, Mapping) else getattr(m, "relative_energy", 0.0))
        obj_meta = meta.get(obj_id, {})
        role = str(obj_meta.get("role", obj_id)).lower()
        raw_label = str(obj_meta.get("raw_label", "")).lower()
        friendly = str(obj_meta.get("label", "")).lower()

        if "speech" in raw_label or "spoken" in friendly or "narration" in raw_label:
            has_spoken_label = True
        if role == "vocals" or "vocal" in obj_id.lower():
            vocal_energy += rel
        elif role != "ambience":
            music_energy += rel

    if has_spoken_label and vocal_energy >= 0.45:
        return "podcast"
    if has_spoken_label and vocal_energy >= 0.25 and music_energy >= 0.20:
        return "film"
    if vocal_energy > 0.72 and music_energy < 0.20:
        return "podcast"
    return "music"


def apply_mode_profile(scene: AuralixScene, mode: ContentMode) -> AuralixScene:
    """Apply mode-specific spatial staging, distance zones, room, and dialogue settings."""
    updated_objs: list[AudioObject] = []

    for obj in scene.objects:
        role = (obj.role or obj.id).lower()
        sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)

        kind = "bed" if role == "ambience" or obj.id == "ambience" else "object"
        zone: DistanceZone = _ROLE_DISTANCE_ZONES.get(role, "mid")
        div = 0.15 if role in ("strings", "synth") else (0.08 if role in ("guitar", "piano") else 0.0)
        el = sph.elevation_deg
        dist = sph.distance_m
        az = sph.azimuth_deg
        gain = obj.gain

        if mode == "music":
            # Restrained height to prevent fatigue; cohesive divergence on wide layers
            if role in ("bass", "drums"):
                el = min(el, -8.0)
            elif role == "vocals":
                el = max(-4.0, min(el, 12.0))
            else:
                el = max(-15.0, min(el, 22.0))
        elif mode == "film":
            # Dialogue anchored dead-center near; wider surrounds & deeper ambience
            if role == "vocals":
                az = 0.0
                el = 6.0
                dist = 1.45
                zone = "near"
                div = 0.0
            elif role in ("strings", "synth", "ambience"):
                dist = min(3.4, dist * 1.18)
                zone = "far"
                div = max(div, 0.22)
        elif mode == "podcast":
            # Voice-first intelligibility: dry near narrator centered, quiet background bed
            if role == "vocals":
                az = 0.0
                el = 4.0
                dist = 1.2
                zone = "near"
                div = 0.0
                gain = max(gain, 1.05)
            elif role == "ambience":
                zone = "near"
                gain = min(gain, 0.35)
            else:
                zone = "mid"
                gain = min(gain, 0.65)

        x, y, z = spherical_to_cartesian(az, el, dist)
        updated_objs.append(
            obj.model_copy(
                update={
                    "kind": kind,
                    "distance_zone": zone,
                    "divergence": round(div, 2),
                    "position": Vec3(x=round(x, 4), y=round(y, 4), z=round(z, 4)),
                    "gain": round(gain, 3),
                }
            )
        )

    if mode == "music":
        room = RoomConfig(enabled=False, size=0.45, damping=0.5, wet_mix=0.10)
        spatial_amount = 0.70
        dialogue_enhance = 0.0
        dynamic_widening = True
    elif mode == "film":
        room = RoomConfig(enabled=True, size=0.62, damping=0.48, wet_mix=0.16)
        spatial_amount = 0.85
        dialogue_enhance = 0.45
        dynamic_widening = True
    else:  # podcast
        room = RoomConfig(enabled=True, size=0.18, damping=0.80, wet_mix=0.05)
        spatial_amount = 0.60
        dialogue_enhance = 0.80
        dynamic_widening = False

    return scene.model_copy(
        update={
            "mode": mode,
            "spatial_amount": spatial_amount,
            "dialogue_enhance": dialogue_enhance,
            "dynamic_widening": dynamic_widening,
            "room": room,
            "objects": updated_objs,
        }
    )
