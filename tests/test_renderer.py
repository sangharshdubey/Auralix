"""Phase 1 pytest suite for Auralix's custom FFT binaural renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import fftconvolve

from auralix.engine.coords import spherical_to_cartesian
from auralix.engine.filters import air_absorption_cutoff_hz, distance_attenuation_gain
from auralix.engine.hrtf import HrtfDataset
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, Vec3


def _rms(channel: np.ndarray) -> float:
    return float(np.sqrt(np.mean(channel * channel)))


def _single_object_scene(x: float, y: float, z: float, gain: float = 1.0, size: float = 0.0) -> AuralixScene:
    return AuralixScene(
        name="Test Scene",
        objects=[
            AudioObject(
                id="src",
                name="Test Source",
                position=Vec3(x=x, y=y, z=z),
                gain=gain,
                size=size,
            )
        ],
    )


def test_90_deg_left_louder_in_left_ear(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source at +90° azimuth (left) must be significantly louder in the left ear."""
    x, y, z = spherical_to_cartesian(azimuth_deg=90.0, elevation_deg=0.0, distance_m=1.5)
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x, y, z), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    assert left_rms > right_rms * 1.5, f"Expected left >> right, got L={left_rms:.4f}, R={right_rms:.4f}"


def test_negative_x_louder_in_left_ear(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source placed directly on the -X axis must be louder in the left ear."""
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x=-2.0, y=0.0, z=0.0), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    assert left_rms > right_rms * 1.5, f"Expected -X left >> right, got L={left_rms:.4f}, R={right_rms:.4f}"


def test_unit_negative_x_louder_in_left_ear(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source at (x=-1, y=0, z=0) must be louder in the left ear than the right ear."""
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x=-1.0, y=0.0, z=0.0), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    assert left_rms > right_rms * 1.5, f"Expected x=-1 left >> right, got L={left_rms:.4f}, R={right_rms:.4f}"


def test_unit_positive_x_louder_in_right_ear(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source at (x=+1, y=0, z=0) must be louder in the right ear than the left ear."""
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x=1.0, y=0.0, z=0.0), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    assert right_rms > left_rms * 1.5, f"Expected x=+1 right >> left, got L={left_rms:.4f}, R={right_rms:.4f}"


def test_90_deg_right_louder_in_right_ear(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source at -90° azimuth (+X, right) must be significantly louder in the right ear."""
    x, y, z = spherical_to_cartesian(azimuth_deg=-90.0, elevation_deg=0.0, distance_m=1.5)
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x, y, z), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    assert right_rms > left_rms * 1.5, f"Expected right >> left, got L={left_rms:.4f}, R={right_rms:.4f}"


def test_front_source_near_equal_ears(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """A source directly in front (-Z, 0°) must have near-equal levels in both ears."""
    renderer = BinauralRenderer(hrtf_dataset)
    out = renderer.render_scene(_single_object_scene(x=0.0, y=0.0, z=-1.5), {"src": test_noise})

    left_rms = _rms(out[:, 0])
    right_rms = _rms(out[:, 1])
    level_diff_db = abs(20.0 * np.log10((left_rms + 1e-12) / (right_rms + 1e-12)))
    assert level_diff_db < 1.5, f"Front source imbalance too large: {level_diff_db:.2f} dB"


def test_farther_source_is_quieter(hrtf_dataset: HrtfDataset, test_tone: np.ndarray) -> None:
    """A source at 6 m must be quieter than the exact same source at 1 m."""
    renderer = BinauralRenderer(
        hrtf_dataset,
        config=RendererConfig(sample_rate=44100, normalize_output=True, target_peak=0.98),
    )
    near = renderer.render_scene(_single_object_scene(0.0, 0.0, -1.0), {"src": test_tone})
    far = renderer.render_scene(_single_object_scene(0.0, 0.0, -6.0), {"src": test_tone})

    near_rms = _rms(near)
    far_rms = _rms(far)
    assert far_rms < near_rms * 0.3, f"Expected far << near, got near={near_rms:.5f}, far={far_rms:.5f}"

    # Sanity-check the physical law helpers directly
    assert distance_attenuation_gain(2.0) == pytest.approx(0.5 * distance_attenuation_gain(1.0))
    assert air_absorption_cutoff_hz(10.0) < air_absorption_cutoff_hz(1.0)


def test_no_clipping_after_normalization(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """Even with very high gain and multiple loud objects, peak must be <= 1.0."""
    scene = AuralixScene(
        name="Loud Mix",
        objects=[
            AudioObject(id="a", name="A", position=Vec3(x=-1.0, y=0.0, z=-0.5), gain=4.0),
            AudioObject(id="b", name="B", position=Vec3(x=1.0, y=0.0, z=-0.5), gain=4.0),
            AudioObject(id="c", name="C", position=Vec3(x=0.0, y=0.0, z=-0.5), gain=4.0),
        ],
    )
    renderer = BinauralRenderer(hrtf_dataset)
    hot_signal = test_noise * 10.0
    out = renderer.render_scene(scene, {"a": hot_signal, "b": hot_signal, "c": hot_signal})

    peak = float(np.max(np.abs(out)))
    assert peak <= 1.0, f"Output clipped! peak={peak:.4f}"
    assert peak > 0.9, f"Expected normalization near target peak, got {peak:.4f}"


def test_block_overlap_add_matches_full_fftconvolve(hrtf_dataset: HrtfDataset, test_noise: np.ndarray) -> None:
    """Block-based overlap-add must equal full single-shot FFT convolution."""
    renderer = BinauralRenderer(
        hrtf_dataset,
        config=RendererConfig(
            sample_rate=44100,
            block_size=512,
            lf_bypass_enabled=False,
            air_absorption_enabled=False,
            normalize_output=False,
        ),
    )
    obj = AudioObject(id="src", name="Src", position=Vec3(x=-1.2, y=0.2, z=-1.0), gain=1.0, size=0.0)
    block_out = renderer.render_object(test_noise, obj)

    hrir_l, hrir_r, _ = renderer._get_hrir_pair(obj)
    ref_l = fftconvolve(test_noise, hrir_l, mode="full")
    ref_r = fftconvolve(test_noise, hrir_r, mode="full")
    assert np.allclose(block_out[:, 0], ref_l, atol=1e-10)
    assert np.allclose(block_out[:, 1], ref_r, atol=1e-10)


def test_scene_json_round_trip_and_validation(tmp_path: Path) -> None:
    """Custom Auralix JSON scene saves/loads cleanly and rejects duplicate object IDs."""
    scene = AuralixScene(
        name="Round Trip",
        objects=[
            AudioObject(id="vocals", name="Vocals", position=Vec3(x=0.0, y=0.3, z=-1.5), gain=1.0, size=0.2),
            AudioObject(id="bass", name="Bass", position=Vec3(x=0.0, y=-0.4, z=-1.2), gain=0.9, size=0.1),
        ],
    )
    json_path = tmp_path / "scene.json"
    scene.to_json(json_path)
    loaded = AuralixScene.from_json(json_path)
    assert loaded == scene

    with pytest.raises(ValueError, match="Duplicate audio object id"):
        AuralixScene(
            objects=[
                AudioObject(id="dup", name="One"),
                AudioObject(id="dup", name="Two"),
            ]
        )


def test_mute_and_solo_filtering() -> None:
    """Active object resolution honors both mute and solo flags."""
    scene = AuralixScene(
        objects=[
            AudioObject(id="v", name="Vocals", solo=True),
            AudioObject(id="d", name="Drums", solo=False),
            AudioObject(id="b", name="Bass", solo=True, mute=True),
        ]
    )
    active_ids = [o.id for o in scene.active_objects()]
    assert active_ids == ["v"]
