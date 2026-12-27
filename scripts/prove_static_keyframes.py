"""Commit 1 proof script: demonstrate two real bugs in current keyframe handling.

  1. ``interpolate_object_position`` uses Cartesian linear interpolation, so a
     2-keyframe left (-1, 0, 0) -> right (+1, 0, 0) move passes straight through
     the listener's head (0, 0, 0) with distance = 0.000 m at t = 1.0 s.
  2. Current offline WAV export (both HRTF ``headphones`` and non-HRTF ``speakers``)
     ignores ``obj.keyframes`` completely, keeping a front-arc moving object
     (left -> front -> right at constant 1.5 m distance) stuck static at front center.

Run:
    .venv/Scripts/python.exe scripts/prove_static_keyframes.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from auralix.config import load_config
from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.dynamics_auto import interpolate_object_position
from auralix.engine.hrtf import load_hrtf
from auralix.engine.output_tuning import render_scene_for_output, render_stereo_speaker_scene
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, Keyframe, OutputTuningConfig, RoomConfig

SR = 44100
DURATION_S = 2.0
RADIUS_M = 1.5
OUT_DIR = Path("data/samples/keyframe_proof")


def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return -120.0 if r <= 1e-12 else 20.0 * math.log10(r)


def _window_stats(audio: np.ndarray, t_start: float, t_end: float) -> tuple[float, float, float]:
    a = int(round(t_start * SR))
    b = min(len(audio), int(round(t_end * SR)))
    seg = audio[a:b]
    l_db = _rms_db(seg[:, 0])
    r_db = _rms_db(seg[:, 1])
    return l_db, r_db, l_db - r_db


def _make_test_tone() -> np.ndarray:
    n = int(round(SR * DURATION_S))
    t = np.arange(n, dtype=np.float64) / SR
    mono = 0.22 * np.sin(2.0 * np.pi * 440.0 * t) + 0.14 * np.sin(2.0 * np.pi * 1200.0 * t)
    # Tiny 5 ms edge fades to avoid end-cap click
    fade = int(0.005 * SR)
    mono[:fade] *= np.linspace(0.0, 1.0, fade)
    mono[-fade:] *= np.linspace(1.0, 0.0, fade)
    return mono


def _make_front_arc_keyframes(num_points: int = 17, radius_m: float = RADIUS_M) -> list[Keyframe]:
    """Build constant-distance front arc: +90 deg (left) -> 0 deg (front) -> -90 deg (right)."""
    kfs: list[Keyframe] = []
    for i in range(num_points):
        frac = i / float(num_points - 1)
        az_deg = 90.0 - 180.0 * frac
        x, y, z = spherical_to_cartesian(az_deg, 0.0, radius_m)
        kfs.append(Keyframe(time_s=round(frac * DURATION_S, 4), x=round(x, 6), y=round(y, 6), z=round(z, 6)))
    return kfs


def _prove_head_pass_through() -> None:
    print("=== PROOF 1: interpolate_object_position ON 2-KEYFRAME LEFT -> RIGHT ===")
    obj = AudioObject(
        id="tone",
        name="Tone",
        position={"x": -1.0, "y": 0.0, "z": 0.0},
        gain=1.0,
        size=0.0,
        keyframes=[
            Keyframe(time_s=0.0, x=-1.0, y=0.0, z=0.0),
            Keyframe(time_s=DURATION_S, x=1.0, y=0.0, z=0.0),
        ],
    )
    print(f"{'t (s)':>6} {'x':>8} {'y':>8} {'z':>8} {'dist (m)':>10} {'note'}")
    min_dist = float("inf")
    for t_s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
        x, y, z = interpolate_object_position(obj, t_s)
        d = math.sqrt(x * x + y * y + z * z)
        min_dist = min(min_dist, d)
        note = "  <-- PASSES THROUGH HEAD!" if d < 1e-6 else ""
        print(f"{t_s:6.2f} {x:8.3f} {y:8.3f} {z:8.3f} {d:10.4f}{note}")
    print(f"Minimum distance along straight 2-keyframe path: {min_dist:.6f} m\n")


def _prove_static_export(tag: str = "after", *, force_static_before: bool = False) -> None:
    cfg = load_config()
    hrtf = load_hrtf(
        cfg.default_hrtf_path,
        target_sr=SR,
        diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
        high_shelf_db=cfg.hrtf.high_shelf_db,
    )
    tone = _make_test_tone()
    arc_kfs = _make_front_arc_keyframes(num_points=17, radius_m=RADIUS_M)

    # Check arc keyframes stay at constant distance r = 1.5 m
    dists = [math.sqrt(k.x * k.x + k.y * k.y + k.z * k.z) for k in arc_kfs]
    tmp_obj = AudioObject(
        id="tone",
        name="Moving Front-Arc Tone",
        position={"x": 0.0, "y": 0.0, "z": -RADIUS_M},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=arc_kfs,
    )
    interp_dists = [
        math.sqrt(sum(c * c for c in interpolate_object_position(tmp_obj, i * 0.05)))
        for i in range(int(DURATION_S / 0.05) + 1)
    ]
    print("=== PROOF 2: FRONT-ARC KEYFRAME EXPORT (LEFT +90 -> FRONT 0 -> RIGHT -90) ===")
    print(
        f"Arc setup: {len(arc_kfs)} keyframes | keyframe dist [{min(dists):.4f}, {max(dists):.4f}] m "
        f"| linear-interp dist [{min(interp_dists):.4f}, {max(interp_dists):.4f}] m"
    )
    print("Static fallback obj.position: (0.0, 0.0, -1.5) [front center, az=0 deg]\n")

    render_cfg = RendererConfig(
        sample_rate=SR,
        interpolation=cfg.hrtf.interpolation,
        idw_neighbors=cfg.hrtf.idw_neighbors,
        lf_bypass_enabled=True,
        lf_crossover_hz=cfg.audio.lf_crossover_hz,
        air_absorption_enabled=False,
        normalize_output=False,
        loudness_match=False,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows = [
        ("Early (Left)", 0.0, 0.4, 0.2),
        ("Mid (Front)", 0.8, 1.2, 1.0),
        ("Late (Right)", 1.6, 2.0, 1.8),
    ]

    suffix = "before_fix" if tag == "before" else "after_fix"
    for preset, prefix in (("headphones", "hrtf_arc"), ("speakers", "speakers_arc")):
        filename = f"{prefix}_{suffix}.wav"
        scene = AuralixScene(
            name=f"Front Arc Proof ({preset}, {tag})",
            sample_rate=SR,
            spatial_amount=1.0,
            room=RoomConfig(enabled=False, wet_mix=0.0),
            output_tuning=OutputTuningConfig(preset=preset, eq_bypass=True, include_eq_in_export=False),
            objects=[tmp_obj],
        )
        if force_static_before:
            # Reproduce pre-Commit-2 static export behavior for honest before/after WAVs
            if preset == "speakers":
                out = render_stereo_speaker_scene(scene, {"tone": tone}, render_cfg)
            else:
                out = BinauralRenderer(hrtf=hrtf, config=render_cfg).render_scene(scene, {"tone": tone})
        else:
            out = render_scene_for_output(
                scene=scene,
                sources={"tone": tone},
                hrtf=hrtf if preset != "speakers" else None,
                config=render_cfg,
            )
        out_path = OUT_DIR / filename
        sf.write(str(out_path), np.clip(out, -0.99, 0.99), SR, subtype="PCM_16")

        print(f"--- Preset: {preset} ({tag}) -> {out_path} ---")
        print(f"{'Window':<14} {'Expected az':>12} {'Left dB':>9} {'Right dB':>9} {'L-R dB':>8}")
        diffs = []
        for label, t0, t1, t_mid in windows:
            ix, iy, iz = interpolate_object_position(tmp_obj, t_mid)
            sph = cartesian_to_spherical(ix, iy, iz)
            l_db, r_db, lr = _window_stats(out, t0, t1)
            diffs.append(lr)
            print(f"{label:<14} {sph.azimuth_deg:+10.1f}° {l_db:9.2f} {r_db:9.2f} {lr:+8.2f}")

        swing_db = max(diffs) - min(diffs)
        verdict = "STATIC (BUG CONFIRMED!)" if swing_db < 1.0 else "MOVING"
        print(f"Total L-R swing across arc: {swing_db:.2f} dB -> {verdict}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prove static-export bug or verify dynamic fix.")
    parser.add_argument(
        "--mode",
        choices=("before", "after", "both"),
        default="both",
        help="Write separate *_before_fix.wav and/or *_after_fix.wav clips.",
    )
    args = parser.parse_args()
    _prove_head_pass_through()
    if args.mode in ("before", "both"):
        _prove_static_export(tag="before", force_static_before=True)
    if args.mode in ("after", "both"):
        _prove_static_export(tag="after", force_static_before=False)


if __name__ == "__main__":
    main()
