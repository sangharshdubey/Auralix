"""Tests for per-object distance zones, divergence, headroom master, and chorus keyframes."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.config import load_config
from auralix.engine.clarity import measure_lufs, true_peak_dbtp
from auralix.engine.dynamics_auto import generate_chorus_keyframes, interpolate_object_position
from auralix.engine.hrtf import load_hrtf
from auralix.engine.renderer import DISTANCE_ZONE_WET, BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, RoomConfig, Vec3


def test_distance_zone_wet_ratios_and_render_energy_order() -> None:
    assert (
        DISTANCE_ZONE_WET["off"]
        < DISTANCE_ZONE_WET["near"]
        < DISTANCE_ZONE_WET["mid"]
        < DISTANCE_ZONE_WET["far"]
    )
    assert DISTANCE_ZONE_WET["off"] == pytest.approx(0.0)

    cfg = load_config()
    sr = 44100
    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=True, high_shelf_db=2.0)
    ren = BinauralRenderer(hrtf, RendererConfig(sample_rate=sr, normalize_output=False))

    # Short impulse-like burst so the reverb tail energy reflects the wet send cleanly
    burst = np.zeros((sr // 2, 2), dtype=np.float64)
    rng = np.random.default_rng(12)
    burst[:2000] = rng.standard_normal((2000, 2)) * 0.25

    tail_energies: list[float] = []
    for zone in ("off", "near", "mid", "far"):
        scene = AuralixScene(
            spatial_amount=1.0,
            room=RoomConfig(enabled=True, size=0.6, damping=0.4, wet_mix=0.22),
            objects=[
                AudioObject(
                    id="lead",
                    name="Lead",
                    role="vocals",
                    distance_zone=zone,  # type: ignore[arg-type]
                    position=Vec3(x=0.0, y=0.0, z=-1.5),
                )
            ],
        )
        out = ren.render_scene(scene, {"lead": burst})
        # Tail strictly after the direct burst finishes
        tail = out[len(burst) // 2 :]
        tail_energies.append(float(np.sqrt(np.mean(tail * tail))))

    assert tail_energies[0] < tail_energies[1] < tail_energies[2] < tail_energies[3]


def test_divergence_blends_direct_stereo_with_binaural() -> None:
    cfg = load_config()
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.stack([0.2 * np.sin(2 * np.pi * 1000 * t), 0.2 * np.sin(2 * np.pi * 1400 * t)], axis=1)
    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=True)
    ren = BinauralRenderer(hrtf, RendererConfig(sample_rate=sr, normalize_output=False))

    scene_focused = AuralixScene(
        spatial_amount=1.0,
        objects=[AudioObject(id="g", name="Guitar", role="guitar", divergence=0.0, position=Vec3(x=-1.5, y=0.0, z=-1.0))],
    )
    scene_diverged = AuralixScene(
        spatial_amount=1.0,
        objects=[AudioObject(id="g", name="Guitar", role="guitar", divergence=0.8, position=Vec3(x=-1.5, y=0.0, z=-1.0))],
    )
    out_focused = ren.render_scene(scene_focused, {"g": sig})
    out_diverged = ren.render_scene(scene_diverged, {"g": sig})

    assert not np.allclose(out_focused[: len(sig)], out_diverged[: len(sig)], atol=1e-3)
    # Diverged bleed raises the quieter contralateral (right) ear relative to focused left-panned object
    rms_r_focused = float(np.sqrt(np.mean(out_focused[: len(sig), 1] ** 2)))
    rms_r_diverged = float(np.sqrt(np.mean(out_diverged[: len(sig), 1] ** 2)))
    assert rms_r_diverged > rms_r_focused


def test_headroom_loudness_mode_targets_minus_18_lufs() -> None:
    cfg = load_config()
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    loud = np.stack([0.55 * np.sin(2 * np.pi * 440 * t), 0.55 * np.sin(2 * np.pi * 554 * t)], axis=1)
    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=True, high_shelf_db=cfg.hrtf.high_shelf_db)
    ren = BinauralRenderer(
        hrtf,
        RendererConfig(
            sample_rate=sr,
            headroom_lufs=-18.0,
            true_peak_limit_dbtp=-1.0,
            normalize_output=True,
            loudness_match=True,
        ),
    )
    scene = AuralixScene(
        loudness_mode="headroom",
        spatial_amount=1.0,
        objects=[AudioObject(id="s", name="Synth", role="synth", position=Vec3(x=0.0, y=0.0, z=-1.6))],
    )
    out = ren.render_scene(scene, {"s": loud}, reference_stereo=loud)
    assert abs(measure_lufs(out, sr) - (-18.0)) < 1.2
    assert true_peak_dbtp(out) <= -0.95


def test_generate_chorus_keyframes_and_interpolation() -> None:
    sr = 44100
    step_s = 2.0
    # 8-second synth stem: quiet verse (0..4 s) -> loud chorus (4..8 s)
    t = np.arange(sr * 8, dtype=np.float64) / sr
    env = np.where(t < 4.0, 0.1, 0.8)
    synth_audio = np.stack([env * np.sin(2 * np.pi * 330 * t)] * 2, axis=1)

    synth_obj = AudioObject(id="synth", name="Synth", role="synth", position=Vec3(x=-1.5, y=0.2, z=-1.2))
    kfs = generate_chorus_keyframes(synth_obj, synth_audio, sr, step_s=step_s)
    assert len(kfs) >= 4
    # Chorus elevation should pull slightly higher than quiet verse
    assert kfs[-1].y > kfs[0].y

    moved = synth_obj.model_copy(update={"keyframes": kfs})
    # Midpoint interpolation between first two keyframes
    p_mid = interpolate_object_position(moved, 0.5 * (kfs[0].time_s + kfs[1].time_s))
    assert p_mid[0] == pytest.approx(0.5 * (kfs[0].x + kfs[1].x), abs=1e-4)
    assert p_mid[1] == pytest.approx(0.5 * (kfs[0].y + kfs[1].y), abs=1e-4)
    assert p_mid[2] == pytest.approx(0.5 * (kfs[0].z + kfs[1].z), abs=1e-4)

    # Vocals stay static (no chorus widening keyframes)
    vocal_obj = AudioObject(id="vocals", name="Vocals", role="vocals", position=Vec3(x=0.0, y=0.2, z=-1.6))
    assert generate_chorus_keyframes(vocal_obj, synth_audio, sr, step_s=step_s) == []
