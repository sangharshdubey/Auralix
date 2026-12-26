"""Energy-reactive dynamic spatial widening (verse stays focused, chorus breathes)."""

from __future__ import annotations

import numpy as np

from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.scene import AudioObject, Keyframe


def generate_chorus_keyframes(
    obj: AudioObject,
    audio: np.ndarray,
    sample_rate: int,
    step_s: float = 2.0,
) -> list[Keyframe]:
    """Generate subtle keyframed motion driven by smoothed RMS energy.

    During louder sections (choruses/drops), wide roles (``strings``, ``synth``,
    ``ambience``) gently pull slightly wider and higher; during quieter verses
    they tighten back in for contrast and intimacy.
    """
    if obj.role not in ("strings", "synth", "ambience") or audio.size == 0:
        return []

    arr = np.asarray(audio, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    duration_s = len(mono) / float(sample_rate)
    if duration_s < step_s * 2:
        return []

    sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
    win = int(round(step_s * sample_rate))
    energies: list[float] = []
    times: list[float] = []
    for start in range(0, len(mono), win):
        chunk = mono[start : start + win]
        if len(chunk) < win // 4:
            continue
        energies.append(float(np.sqrt(np.mean(chunk * chunk))))
        times.append(round(start / float(sample_rate), 2))

    if not energies:
        return []
    e_min, e_max = min(energies), max(energies)
    span = e_max - e_min
    if span < 1e-4:
        return []

    kfs: list[Keyframe] = []
    for t_s, e in zip(times, energies):
        norm = (e - e_min) / span  # 0 (quiet verse) -> 1 (loud chorus)
        el = sph.elevation_deg + (norm - 0.5) * 10.0
        dist = sph.distance_m + (norm - 0.5) * 0.45
        az = sph.azimuth_deg + (norm - 0.5) * (14.0 if sph.azimuth_deg >= 0 else -14.0)
        x, y, z = spherical_to_cartesian(az, el, dist)
        kfs.append(Keyframe(time_s=t_s, x=round(x, 4), y=round(y, 4), z=round(z, 4)))
    return kfs


def interpolate_object_position(obj: AudioObject, time_s: float) -> tuple[float, float, float]:
    """Return linearly interpolated (x, y, z) from ``obj.keyframes`` (or static position)."""
    if not obj.keyframes:
        return (obj.position.x, obj.position.y, obj.position.z)

    kfs = sorted(obj.keyframes, key=lambda k: k.time_s)
    if time_s <= kfs[0].time_s:
        return (kfs[0].x, kfs[0].y, kfs[0].z)
    if time_s >= kfs[-1].time_s:
        return (kfs[-1].x, kfs[-1].y, kfs[-1].z)

    for i in range(len(kfs) - 1):
        a, b = kfs[i], kfs[i + 1]
        if a.time_s <= time_s <= b.time_s:
            frac = (time_s - a.time_s) / max(1e-6, b.time_s - a.time_s)
            return (
                a.x + (b.x - a.x) * frac,
                a.y + (b.y - a.y) * frac,
                a.z + (b.z - a.z) * frac,
            )
    return (obj.position.x, obj.position.y, obj.position.z)
