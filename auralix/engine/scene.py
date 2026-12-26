"""Custom Auralix object-based spatial scene schema (JSON).

This is an original, open JSON format designed specifically for Auralix.
It does not copy or claim compatibility with any commercial spatial format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Vec3(BaseModel):
    """3D Cartesian position in meters (listener at origin, -Z front, -X left, +Y up)."""

    x: float = 0.0
    y: float = 0.0
    z: float = -1.0


class Keyframe(BaseModel):
    """Time-stamped dynamic object position (in seconds)."""

    time_s: float = Field(..., ge=0.0)
    x: float
    y: float
    z: float


DistanceZone = Literal["off", "near", "mid", "far"]
ObjectKind = Literal["object", "bed"]
ContentMode = Literal["music", "film", "podcast"]
LoudnessMode = Literal["match", "headroom"]
OutputPreset = Literal["headphones", "earbuds", "speakers"]
EqFilterType = Literal["lowshelf", "peaking", "highshelf"]


def _default_flat_eq_bands() -> list["EqBand"]:
    """Default 10-band ISO octave parametric EQ (flat starting point)."""
    specs: list[tuple[str, EqFilterType, float, float]] = [
        ("b1", "lowshelf", 31.25, 0.707),
        ("b2", "peaking", 62.5, 1.0),
        ("b3", "peaking", 125.0, 1.0),
        ("b4", "peaking", 250.0, 1.0),
        ("b5", "peaking", 500.0, 1.0),
        ("b6", "peaking", 1000.0, 1.0),
        ("b7", "peaking", 2000.0, 1.0),
        ("b8", "peaking", 4000.0, 1.0),
        ("b9", "peaking", 8000.0, 1.0),
        ("b10", "highshelf", 16000.0, 0.707),
    ]
    return [
        EqBand(id=bid, type=ftype, freq_hz=freq, gain_db=0.0, q=q, enabled=True)
        for bid, ftype, freq, q in specs
    ]


class EqBand(BaseModel):
    """Single parametric EQ band matching standard RBJ biquad parameters."""

    id: str = Field(..., min_length=1, max_length=32)
    type: EqFilterType = "peaking"
    freq_hz: float = Field(default=1000.0, ge=20.0, le=20000.0)
    gain_db: float = Field(default=0.0, ge=-18.0, le=18.0)
    q: float = Field(default=1.0, ge=0.2, le=10.0)
    enabled: bool = True


class DetailConfig(BaseModel):
    """Gentle multiband upward compression & gated side lift (0–100%, default 0%)."""

    enabled: bool = True
    amount: float = Field(default=0.0, ge=0.0, le=100.0, description="Detail amount 0–100%")
    gate_threshold_db: float = Field(
        default=-52.0,
        ge=-72.0,
        le=-30.0,
        description="Noise gate floor (dBFS); silence/hiss below this is never boosted",
    )
    side_boost_enabled: bool = True


class OutputTuningConfig(BaseModel):
    """Output path preset, 10–16 band parametric EQ, AutoEq metadata, and export flags."""

    preset: OutputPreset = "headphones"
    profile_name: str = Field(
        default="Headphones (Flat Reference · Starting Point)",
        max_length=120,
    )
    is_autoeq: bool = False
    autoeq_preamp_db: float | None = Field(default=None, ge=-24.0, le=12.0)
    eq_bypass: bool = False
    include_eq_in_export: bool = True
    lufs_match_ab: bool = True
    bands: list[EqBand] = Field(default_factory=_default_flat_eq_bands, min_length=1, max_length=16)

    @field_validator("bands")
    @classmethod
    def _unique_band_ids(cls, items: list[EqBand]) -> list[EqBand]:
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                raise ValueError(f"Duplicate EQ band id: '{item.id}'")
            seen.add(item.id)
        return items


class AudioObject(BaseModel):
    """A single sound object (or diffuse bed) placed in 3D space around the listener."""

    id: str = Field(..., min_length=1, max_length=64, description="Unique identifier (e.g. 'vocals')")
    name: str = Field(..., min_length=1, max_length=80, description="Display label")
    position: Vec3 = Field(default_factory=Vec3)
    gain: float = Field(default=1.0, ge=0.0, le=4.0, description="Linear gain multiplier")
    size: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Apparent source spread (0 = point source, 1 = wide diffused source)",
    )
    divergence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Cohesive bleed into the diffuse surround bed (0 = focused, 1 = blended)",
    )
    kind: ObjectKind = Field(default="object", description="'object' (discrete) or 'bed' (diffuse)")
    distance_zone: DistanceZone = Field(
        default="mid",
        description="Per-object binaural distance profile (off=0%, near=6%, mid=18%, far=42% wet)",
    )
    keyframes: list[Keyframe] = Field(
        default_factory=list,
        description="Optional time-stamped dynamic trajectory keyframes",
    )
    mute: bool = False
    solo: bool = False
    color: str = Field(default="#FFB347", description="UI sphere hex color")
    label: str = Field(default="", description="Detected AudioSet friendly label")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Label detection confidence (0..1)")
    role: str = Field(default="", description="Instrument staging role (vocals, guitar, piano, ambience, ...)")


class RoomConfig(BaseModel):
    """Optional room acoustics parameters (light default wet_mix=0.10 to preserve clarity)."""

    enabled: bool = False
    size: float = Field(default=0.45, ge=0.0, le=1.0)
    damping: float = Field(default=0.5, ge=0.0, le=1.0)
    wet_mix: float = Field(default=0.10, ge=0.0, le=1.0)


class AuralixScene(BaseModel):
    """Top-level Auralix scene document."""

    format: Literal["auralix-scene"] = "auralix-scene"
    version: str = "1.0"
    name: str = "Untitled Scene"
    hrtf: str = "mit_kemar"
    sample_rate: int = Field(default=44100, ge=8000, le=192000)
    spatial_amount: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Dry/wet spatial blend (0 = original stereo, 1 = full binaural 3D render)",
    )
    mode: ContentMode = Field(
        default="music",
        description="Content-adaptive spatial mode: music, film, or podcast",
    )
    dialogue_enhance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Speech presence boost + background sidechain ducking (0 = off, 1 = strong)",
    )
    loudness_mode: LoudnessMode = Field(
        default="match",
        description="'match' (match original LUFS for A/B) or 'headroom' (-18 LUFS spatial master)",
    )
    dynamic_widening: bool = Field(
        default=False,
        description="Automatically widen synth/strings/ambience during louder chorus sections",
    )
    room: RoomConfig = Field(default_factory=RoomConfig)
    detail: DetailConfig = Field(default_factory=DetailConfig)
    output_tuning: OutputTuningConfig = Field(default_factory=OutputTuningConfig)
    objects: list[AudioObject] = Field(default_factory=list)

    @field_validator("objects")
    @classmethod
    def _unique_object_ids(cls, items: list[AudioObject]) -> list[AudioObject]:
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                raise ValueError(f"Duplicate audio object id: '{item.id}'")
            seen.add(item.id)
        return items

    def active_objects(self) -> list[AudioObject]:
        """Return objects that should be audible after applying mute/solo rules."""
        any_solo = any(obj.solo for obj in self.objects)
        if any_solo:
            return [obj for obj in self.objects if obj.solo and not obj.mute]
        return [obj for obj in self.objects if not obj.mute]

    def get_object(self, object_id: str) -> AudioObject | None:
        for obj in self.objects:
            if obj.id == object_id:
                return obj
        return None

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "AuralixScene":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)
