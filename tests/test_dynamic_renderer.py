"""Commit 2 pytest suite: dynamic spherical-arc keyframe rendering (HRTF & Speakers)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.signal import fftconvolve

from auralix.config import load_config
from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.dynamic_renderer import (
    interpolate_object_position_arc,
    interpolate_object_spherical,
    render_object_dynamic,
    render_scene_dynamic,
    render_stereo_speaker_scene_dynamic,
)
from auralix.engine.hrtf import HrtfDataset, load_hrtf
from auralix.engine.output_tuning import render_scene_for_output, render_stereo_speaker_scene
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, Keyframe, OutputTuningConfig, RoomConfig, Vec3

SR = 44100


def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return -120.0 if r <= 1e-12 else 20.0 * math.log10(r)


def _tone(duration_s: float = 2.0, freqs: tuple[float, ...] = (440.0, 1200.0), amp: float = 0.2) -> np.ndarray:
    n = int(round(SR * duration_s))
    t = np.arange(n, dtype=np.float64) / SR
    sig = sum(amp / len(freqs) * np.sin(2.0 * np.pi * f * t) for f in freqs)
    return sig.astype(np.float64)


def _load_kemar() -> HrtfDataset:
    cfg = load_config()
    return load_hrtf(
        cfg.default_hrtf_path,
        target_sr=SR,
        diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
        high_shelf_db=cfg.hrtf.high_shelf_db,
    )


def _base_cfg(*, air: bool = False) -> RendererConfig:
    return RendererConfig(
        sample_rate=SR,
        lf_bypass_enabled=True,
        lf_crossover_hz=150.0,
        air_absorption_enabled=air,
        normalize_output=False,
        loudness_match=False,
    )


def _arc_kfs(duration_s: float = 2.0, radius_m: float = 1.5, n: int = 17) -> list[Keyframe]:
    kfs = []
    for i in range(n):
        u = i / float(n - 1)
        x, y, z = spherical_to_cartesian(90.0 - 180.0 * u, 0.0, radius_m)
        kfs.append(Keyframe(time_s=round(u * duration_s, 4), x=x, y=y, z=z))
    return kfs


def test_two_keyframe_left_to_right_uses_front_arc_never_enters_head_no_spike() -> None:
    """2 keyframes (-1,0,0) -> (+1,0,0) must stay on front arc at r=1.0 m with no loudness spike."""
    hrtf = _load_kemar()
    obj = AudioObject(
        id="t",
        name="TwoKF",
        position={"x": 0.0, "y": 0.0, "z": -1.0},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=[
            Keyframe(time_s=0.0, x=-1.0, y=0.0, z=0.0),
            Keyframe(time_s=2.0, x=1.0, y=0.0, z=0.0),
        ],
    )
    # Check trajectory geometry across the entire duration
    for u in np.linspace(0.0, 1.0, 41):
        t_s = float(u * 2.0)
        az, el, d = interpolate_object_spherical(obj, t_s)
        x, y, z = interpolate_object_position_arc(obj, t_s)
        assert d == pytest.approx(1.0, abs=1e-4)
        assert math.hypot(x, y, z) == pytest.approx(1.0, abs=1e-4)
        # Must stay in front hemisphere (z <= 0)
        assert z <= 1e-6
        assert abs(el) < 1e-5
    # Exact midpoint must be dead front (0 deg, z = -1.0)
    mx, my, mz = interpolate_object_position_arc(obj, 1.0)
    assert mx == pytest.approx(0.0, abs=1e-5)
    assert mz == pytest.approx(-1.0, abs=1e-5)

    tone = _tone(2.0)
    cfg = _base_cfg()

    for preset in ("headphones", "speakers"):
        scene = AuralixScene(
            name=f"2KF {preset}",
            sample_rate=SR,
            spatial_amount=1.0,
            room=RoomConfig(enabled=False, wet_mix=0.0),
            output_tuning=OutputTuningConfig(preset=preset, eq_bypass=True, include_eq_in_export=False),
            objects=[obj],
        )
        out = render_scene_for_output(
            scene=scene, sources={"t": tone}, hrtf=hrtf if preset != "speakers" else None, config=cfg
        )
        early = out[: int(0.4 * SR)]
        mid = out[int(0.8 * SR) : int(1.2 * SR)]
        late = out[int(1.6 * SR) : int(2.0 * SR)]

        assert _rms_db(early[:, 0]) - _rms_db(early[:, 1]) > 5.0
        assert abs(_rms_db(mid[:, 0]) - _rms_db(mid[:, 1])) < 1.0
        assert _rms_db(late[:, 1]) - _rms_db(late[:, 0]) > 5.0

        # No loudness spike (e.g., if it had passed through head, 1/d would explode to +12 dB)
        ref_front = render_scene_for_output(
            scene=scene.model_copy(update={"objects": [obj.model_copy(update={"keyframes": []})]}),
            sources={"t": tone},
            hrtf=hrtf if preset != "speakers" else None,
            config=cfg,
        )
        ref_rms = _rms_db(ref_front[: len(tone)])
        max_win_rms = max(
            _rms_db(out[i : i + 2048]) for i in range(0, len(tone) - 2048, 2048)
        )
        assert max_win_rms - ref_rms < 3.5, f"{preset} spiked by {max_win_rms - ref_rms:.2f} dB"


def test_unequal_distances_rear_move_and_elevation_moves() -> None:
    """Verify unequal radii, moves behind listener, and moves above/below + pole."""
    # 1. Unequal distances: 1.0 m -> 4.0 m in front
    obj_dist = AudioObject(
        id="d",
        name="DistMove",
        position={"x": 0.0, "y": 0.0, "z": -1.0},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=[
            Keyframe(time_s=0.0, x=0.0, y=0.0, z=-1.0),
            Keyframe(time_s=2.0, x=0.0, y=0.0, z=-4.0),
        ],
    )
    _, _, d0 = interpolate_object_spherical(obj_dist, 0.0)
    _, _, dm = interpolate_object_spherical(obj_dist, 1.0)
    _, _, d1 = interpolate_object_spherical(obj_dist, 2.0)
    assert d0 == pytest.approx(1.0, abs=1e-4)
    assert dm == pytest.approx(2.5, abs=1e-4)
    assert d1 == pytest.approx(4.0, abs=1e-4)

    tone = _tone(2.0)
    cfg = _base_cfg(air=True)
    spk_out = render_stereo_speaker_scene_dynamic(
        AuralixScene(
            name="DistSpk",
            sample_rate=SR,
            spatial_amount=1.0,
            room=RoomConfig(enabled=False, wet_mix=0.0),
            objects=[obj_dist],
        ),
        {"d": tone},
        cfg,
    )
    early_db = _rms_db(spk_out[: int(0.3 * SR)])
    late_db = _rms_db(spk_out[int(1.7 * SR) : int(2.0 * SR)])
    assert early_db - late_db > 9.0, f"Expected distance drop >9 dB, got {early_db - late_db:.2f} dB"

    # 2. Move behind listener: +120 deg -> -120 deg MUST travel via rear (180 deg, z > 0)
    ax, ay, az = spherical_to_cartesian(120.0, 0.0, 2.0)
    bx, by, bz = spherical_to_cartesian(-120.0, 0.0, 2.0)
    obj_rear = AudioObject(
        id="r",
        name="RearMove",
        position={"x": ax, "y": ay, "z": az},
        keyframes=[
            Keyframe(time_s=0.0, x=ax, y=ay, z=az),
            Keyframe(time_s=2.0, x=bx, y=by, z=bz),
        ],
    )
    rx, ry, rz = interpolate_object_position_arc(obj_rear, 1.0)
    r_az, r_el, r_d = interpolate_object_spherical(obj_rear, 1.0)
    assert rz > 1.9 and abs(abs(r_az) - 180.0) < 1e-3 and r_d == pytest.approx(2.0, abs=1e-4)

    # 3. Vertical move below -> above (front hemisphere, constant radius)
    x0, y0, z0 = spherical_to_cartesian(0.0, -45.0, 2.0)
    x1, y1, z1 = spherical_to_cartesian(0.0, 45.0, 2.0)
    obj_elev = AudioObject(
        id="e",
        name="ElevMove",
        position={"x": x0, "y": y0, "z": z0},
        keyframes=[
            Keyframe(time_s=0.0, x=x0, y=y0, z=z0),
            Keyframe(time_s=2.0, x=x1, y=y1, z=z1),
        ],
    )
    e_az, e_el, e_d = interpolate_object_spherical(obj_elev, 1.0)
    assert e_az == pytest.approx(0.0, abs=1e-4)
    assert e_el == pytest.approx(0.0, abs=1e-4)
    assert e_d == pytest.approx(2.0, abs=1e-4)

    # 4. Pole move (front -> straight overhead (0, 2, 0)) keeps azimuth steady without spinning
    obj_pole = AudioObject(
        id="p",
        name="PoleMove",
        position={"x": 0.0, "y": 0.0, "z": -2.0},
        keyframes=[
            Keyframe(time_s=0.0, x=0.0, y=0.0, z=-2.0),
            Keyframe(time_s=2.0, x=0.0, y=2.0, z=0.0),
        ],
    )
    p_az, p_el, p_d = interpolate_object_spherical(obj_pole, 1.0)
    assert p_az == pytest.approx(0.0, abs=1e-4)
    assert p_el == pytest.approx(45.0, abs=1e-4)
    assert p_d == pytest.approx(2.0, abs=1e-4)


def test_static_equivalence_matches_binaural_renderer_and_speaker_path() -> None:
    """Static objects through dynamic renderers must match existing renderers closely."""
    hrtf = _load_kemar()
    cfg = _base_cfg(air=True)
    tone = _tone(1.0)
    obj = AudioObject(
        id="s",
        name="Static",
        position={"x": -1.2, "y": 0.4, "z": -1.6},
        gain=0.9,
        size=0.2,
        distance_zone="off",
        keyframes=[],
    )
    scene = AuralixScene(
        name="StaticEq",
        sample_rate=SR,
        spatial_amount=1.0,
        room=RoomConfig(enabled=False, wet_mix=0.0),
        objects=[obj],
    )

    ref_hrtf = BinauralRenderer(hrtf=hrtf, config=cfg).render_scene(scene, {"s": tone})
    dyn_hrtf = render_scene_dynamic(scene, {"s": tone}, hrtf, cfg)
    n = min(len(ref_hrtf), len(dyn_hrtf))
    err = dyn_hrtf[:n] - ref_hrtf[:n]
    snr = 10.0 * math.log10((np.sum(ref_hrtf[:n] ** 2) + 1e-18) / (np.sum(err ** 2) + 1e-18))
    assert snr > 100.0, f"HRTF static equivalence SNR too low: {snr:.2f} dB"
    assert abs(_rms_db(dyn_hrtf[:n]) - _rms_db(ref_hrtf[:n])) < 0.01

    ref_spk = render_stereo_speaker_scene(scene, {"s": tone}, cfg)
    dyn_spk = render_stereo_speaker_scene_dynamic(scene, {"s": tone}, cfg)
    err_s = dyn_spk - ref_spk
    snr_s = 10.0 * math.log10((np.sum(ref_spk ** 2) + 1e-18) / (np.sum(err_s ** 2) + 1e-18))
    assert snr_s > 120.0, f"Speakers static equivalence SNR too low: {snr_s:.2f} dB"


def test_clicks_level_dips_vs_static_same_position_and_convolution_tail() -> None:
    """Compare each sweep moment against a static render at that exact position + check clicks & tail."""
    hrtf = _load_kemar()
    cfg = _base_cfg()
    tone = _tone(2.0, freqs=(1000.0,), amp=0.25)
    obj = AudioObject(
        id="m",
        name="Arc",
        position={"x": 0.0, "y": 0.0, "z": -1.5},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=_arc_kfs(2.0, 1.5, n=17),
    )
    scene = AuralixScene(
        name="Sweep",
        sample_rate=SR,
        spatial_amount=1.0,
        room=RoomConfig(enabled=False, wet_mix=0.0),
        objects=[obj],
    )

    dyn_hrtf = render_scene_dynamic(scene, {"m": tone}, hrtf, cfg)
    dyn_spk = render_stereo_speaker_scene_dynamic(scene, {"m": tone}, cfg)

    # 1. Click check: max sample-to-sample step on continuous 1 kHz sine stays smooth
    max_step_static = float(np.max(np.abs(np.diff(tone))))
    for name, audio in (("HRTF", dyn_hrtf[: len(tone)]), ("Speakers", dyn_spk[: len(tone)])):
        max_step = float(np.max(np.abs(np.diff(audio, axis=0))))
        assert max_step < max_step_static * 2.5, f"{name} click detected: step={max_step:.5f} vs {max_step_static:.5f}"

    # 2. Level-dip check: compare EACH moment against a static render at the EXACT SAME position
    win_half = int(0.05 * SR)  # 100 ms centered window
    for t_s in (0.2, 0.6, 1.0, 1.4, 1.8):
        px, py, pz = interpolate_object_position_arc(obj, t_s)
        static_obj = obj.model_copy(update={"position": Vec3(x=px, y=py, z=pz), "keyframes": []})
        static_scene = scene.model_copy(update={"objects": [static_obj]})

        c = int(round(t_s * SR))
        a, b = c - win_half, c + win_half

        st_h = BinauralRenderer(hrtf=hrtf, config=cfg).render_scene(static_scene, {"m": tone})
        diff_h = _rms_db(dyn_hrtf[a:b]) - _rms_db(st_h[a:b])
        assert abs(diff_h) < 1.0, f"HRTF level dip/bump at t={t_s}s: {diff_h:+.2f} dB vs static same pos"

        st_s = render_stereo_speaker_scene(static_scene, {"m": tone}, cfg)
        diff_s = _rms_db(dyn_spk[a:b]) - _rms_db(st_s[a:b])
        assert abs(diff_s) < 0.25, f"Speakers level dip/bump at t={t_s}s: {diff_s:+.2f} dB vs static same pos"

    # 3. Convolution tail check: impulse near end preserves full tail length & energy
    n_imp = 2048
    imp = np.zeros(n_imp, dtype=np.float64)
    imp[-64] = 1.0
    static_end = AudioObject(
        id="imp",
        name="Imp",
        position={"x": -1.0, "y": 0.0, "z": -1.0},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=[],
    )
    out_imp = render_object_dynamic(imp, static_end, hrtf, _base_cfg())
    expected_len = n_imp + hrtf.num_taps - 1
    assert out_imp.shape == (expected_len, 2)
    ref_imp = BinauralRenderer(hrtf=hrtf, config=_base_cfg()).render_object(imp, static_end)
    tail_ref = ref_imp[n_imp:]
    tail_out = out_imp[n_imp:]
    assert float(np.sum(tail_ref ** 2)) > 1e-8
    tail_snr = 10.0 * math.log10(
        (np.sum(tail_ref ** 2) + 1e-18) / (np.sum((tail_out - tail_ref) ** 2) + 1e-18)
    )
    assert tail_snr > 100.0, f"Tail mismatch SNR: {tail_snr:.2f} dB"


def test_dynamic_widening_generates_and_renders_moving_pad() -> None:
    """When scene.dynamic_widening is True, chorus keyframes actually alter L/R over time."""
    hrtf = _load_kemar()
    cfg = _base_cfg()
    n = int(6.0 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Quiet verse (0..2s), loud chorus (2..4s), quiet outro (4..6s)
    env = np.where((t >= 2.0) & (t < 4.0), 1.0, 0.1)
    pad = env * 0.25 * np.sin(2.0 * np.pi * 600.0 * t)

    obj = AudioObject(
        id="synth",
        name="Synth Pad",
        role="synth",
        position={"x": -1.2, "y": 0.4, "z": -1.2},
        gain=1.0,
        size=0.0,
        distance_zone="off",
        keyframes=[],
    )
    sc_static = AuralixScene(
        name="StaticPad", sample_rate=SR, spatial_amount=1.0, dynamic_widening=False,
        room=RoomConfig(enabled=False, wet_mix=0.0), objects=[obj],
    )
    sc_dyn = sc_static.model_copy(update={"dynamic_widening": True})

    out_static = render_scene_for_output(sc_static, {"synth": pad}, hrtf=hrtf, config=cfg)
    out_dyn = render_scene_for_output(sc_dyn, {"synth": pad}, hrtf=hrtf, config=cfg)

    a, b = int(2.2 * SR), int(3.8 * SR)
    err = out_dyn[a:b] - out_static[a:b]
    diff_rms = float(np.sqrt(np.mean(err ** 2)))
    assert diff_rms > 1e-3, f"dynamic_widening produced no audible motion (diff_rms={diff_rms})"
