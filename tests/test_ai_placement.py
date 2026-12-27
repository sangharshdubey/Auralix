"""Phase 2 pytest suite: 3-stage AI upmixing, residual splitting, labeling, caching, and placement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from auralix.ai.analyzer import analyze_stem, analyze_stems
from auralix.ai.labeler import label_audio_object, map_audioset_label
from auralix.ai.placement import generate_initial_scene, place_stems
from auralix.ai.separator import (
    STAGE1_STEM_NAMES,
    AudioValidationError,
    _cache_key,
    compute_reconstruction_snr_db,
    load_audio_for_separation,
    separate_song,
)
from auralix.engine.coords import cartesian_to_spherical


def _fake_stage1_backend(
    stereo_audio: np.ndarray,
    sample_rate: int,
    model_name: str,
    segment_seconds: int,
    requested_device: str,
    progress_cb,
) -> tuple[dict[str, np.ndarray], str]:
    """Deterministic 6-stem mock: vocals/drums/bass active, guitar/piano silent, residual remains."""
    progress_cb(30.0, "Stage 1/3: Mock separating 6 stems...")
    zeros = np.zeros_like(stereo_audio, dtype=np.float32)
    return {
        "vocals": (stereo_audio * 0.30).astype(np.float32),
        "drums": (stereo_audio * 0.25).astype(np.float32),
        "bass": (stereo_audio * 0.20).astype(np.float32),
        "guitar": zeros,  # intentionally silent -> cleanup must remove
        "piano": zeros,   # intentionally silent -> cleanup must remove
    }, "cpu"


def _fake_tagger(audio: np.ndarray, sample_rate: int) -> list[tuple[str, float]]:
    return [("Electric guitar", 0.72), ("Synthesizer", 0.25)]


def test_unsupported_format_raises_friendly_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "song.xyz"
    bad_file.write_bytes(b"not audio")
    with pytest.raises(AudioValidationError, match="Unsupported audio format"):
        separate_song(bad_file, cache_root=tmp_path / "cache", backend_fn=_fake_stage1_backend)


def test_very_short_audio_raises_friendly_error(tmp_path: Path) -> None:
    sr = 44100
    short = np.zeros((sr // 4, 2), dtype=np.float32)
    short_wav = tmp_path / "short.wav"
    sf.write(str(short_wav), short, sr)
    with pytest.raises(AudioValidationError, match="too short"):
        load_audio_for_separation(short_wav)


def test_missing_file_raises_friendly_error(tmp_path: Path) -> None:
    with pytest.raises(AudioValidationError, match="not found"):
        separate_song(tmp_path / "does_not_exist.wav", cache_root=tmp_path / "cache")


def test_mono_input_converted_to_stereo(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    mono = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    mono_wav = tmp_path / "mono.wav"
    sf.write(str(mono_wav), mono, sr)

    stereo, out_sr, orig_dur, was_mono = load_audio_for_separation(mono_wav)
    assert was_mono is True
    assert out_sr == 44100
    assert stereo.ndim == 2 and stereo.shape[1] == 2
    assert orig_dur == pytest.approx(1.5, abs=0.05)
    assert np.allclose(stereo[:, 0], stereo[:, 1])


def test_preview_mode_slices_to_30_seconds(tmp_path: Path) -> None:
    sr = 22050
    long_stereo = np.zeros((sr * 35, 2), dtype=np.float32)
    long_wav = tmp_path / "long.wav"
    sf.write(str(long_wav), long_stereo, sr)

    audio, out_sr, orig_dur, was_mono = load_audio_for_separation(
        long_wav, target_sr=44100, preview=True, preview_seconds=30.0
    )
    assert was_mono is False
    assert out_sr == 44100
    assert orig_dur == pytest.approx(35.0, abs=0.1)
    assert audio.shape[0] / float(out_sr) == pytest.approx(30.0, abs=0.1)


def test_pipeline_reconstructs_original_no_other_removes_silent_and_caches(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    rng = np.random.default_rng(123)
    left = 0.22 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 1200 * t) + 0.02 * rng.standard_normal(len(t)).astype(np.float32)
    right = 0.22 * np.sin(2 * np.pi * 330 * t) + 0.08 * np.sin(2 * np.pi * 2400 * t) + 0.02 * rng.standard_normal(len(t)).astype(np.float32)
    stereo = np.stack([left, right], axis=1).astype(np.float32)

    wav_path = tmp_path / "track.wav"
    cache_dir = tmp_path / "cache"
    sf.write(str(wav_path), stereo, sr, subtype="FLOAT")

    calls = 0

    def counting_backend(*args):
        nonlocal calls
        calls += 1
        return _fake_stage1_backend(*args)

    events: list[tuple[float, str]] = []
    res = separate_song(
        wav_path,
        cache_root=cache_dir,
        preview=True,
        progress_cb=lambda p, m: events.append((p, m)),
        backend_fn=counting_backend,
        tagger_fn=_fake_tagger,
    )
    assert res.cached is False
    assert calls == 1
    assert events[-1][0] == pytest.approx(100.0)
    messages = " ".join(m for _, m in events)
    assert "Stage 1/3" in messages
    assert "Stage 2/3" in messages
    assert "Stage 3/3" in messages

    # 1. Silent Stage 1 stems (guitar, piano) MUST be removed
    assert "guitar" not in res.stems
    assert "piano" not in res.stems
    assert "vocals" in res.stems
    assert "drums" in res.stems
    assert "bass" in res.stems

    # 2. NO object anywhere may be named "Other"
    for obj_id, meta in res.object_metadata.items():
        assert obj_id.lower() != "other"
        assert str(meta["name"]).lower() != "other"
        assert str(meta["label"]).lower() != "other"

    # 3. Exact additive reconstruction SNR (print SNR in dB!)
    loaded_objs = {k: sf.read(str(v), dtype="float32", always_2d=True)[0] for k, v in res.stems.items()}
    snr_db = compute_reconstruction_snr_db(stereo, loaded_objs)
    print(f"\n[TEST] Reconstruction SNR: {snr_db:.2f} dB across {len(loaded_objs)} objects")
    assert snr_db > 40.0, f"Reconstruction SNR too low: {snr_db:.2f} dB"

    # 4. Second run hits disk cache without rerunning Demucs
    cached_res = separate_song(
        wav_path,
        cache_root=cache_dir,
        preview=True,
        backend_fn=counting_backend,
        tagger_fn=_fake_tagger,
    )
    assert cached_res.cached is True
    assert calls == 1
    assert cached_res.cache_key == res.cache_key


def test_label_mapping_known_and_safe_fallback() -> None:
    elec = map_audioset_label("Electric guitar", 0.78, fallback_label="Mid synth layer", fallback_role="synth")
    assert elec.friendly_label == "Electric guitar"
    assert elec.role == "guitar"
    assert elec.used_fallback is False

    piano = map_audioset_label("Electric piano", 0.45, fallback_label="Mid synth layer", fallback_role="synth")
    assert piano.friendly_label == "Electric piano"
    assert piano.role == "piano"

    # Low confidence -> descriptive safe fallback
    low = map_audioset_label("Electric guitar", 0.05, fallback_label="Mid synth layer", fallback_role="synth", threshold=0.18)
    assert low.friendly_label == "Mid synth layer"
    assert low.used_fallback is True

    # Unknown / generic label -> safe fallback (never "Other")
    unk = map_audioset_label("Weird unknown sound 99", 0.90, fallback_label="Warm pad layer", fallback_role="synth")
    assert unk.friendly_label == "Warm pad layer"
    assert unk.used_fallback is True

    gen = map_audioset_label("Other", 0.95, fallback_label="Ambience", fallback_role="ambience")
    assert gen.friendly_label == "Ambience"
    assert gen.used_fallback is True


def test_analyzer_stereo_width_and_spectral_centroid() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    low_mono = 0.3 * np.sin(2.0 * np.pi * 100.0 * t)
    high_l = 0.3 * np.sin(2.0 * np.pi * 4000.0 * t)
    high_r = -high_l  # pure side signal -> maximum stereo width

    m_low = analyze_stem("bass", np.stack([low_mono, low_mono], axis=1), sr)
    m_wide = analyze_stem("strings_pad_1", np.stack([high_l, high_r], axis=1), sr)

    assert m_low.stereo_width < 0.01
    assert m_wide.stereo_width > 0.95
    assert m_wide.spectral_centroid_hz > m_low.spectral_centroid_hz * 10.0
    assert m_low.low_ratio > 0.9
    assert m_wide.high_ratio > 0.5


def test_placement_anchors_and_guitar_side_alternation() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    vocals = np.stack([0.25 * np.sin(2 * np.pi * 1500 * t)] * 2, axis=1)
    bass = np.stack([0.30 * np.sin(2 * np.pi * 80 * t)] * 2, axis=1)
    drums = np.stack([0.2 * np.sin(2 * np.pi * 180 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=1)
    gtr_1 = np.stack([0.2 * np.sin(2 * np.pi * 800 * t)] * 2, axis=1)
    gtr_2 = np.stack([0.2 * np.sin(2 * np.pi * 1100 * t)] * 2, axis=1)
    piano = np.stack([0.2 * np.sin(2 * np.pi * 600 * t)] * 2, axis=1)
    amb = np.stack([0.05 * np.sin(2 * np.pi * 500 * t), -0.05 * np.sin(2 * np.pi * 500 * t)], axis=1)

    meta = {
        "vocals": {"name": "Vocals", "label": "Vocals", "role": "vocals", "confidence": 0.95},
        "drums": {"name": "Drums", "label": "Drums", "role": "drums", "confidence": 0.92},
        "bass": {"name": "Bass", "label": "Bass guitar", "role": "bass", "confidence": 0.88},
        "guitar": {"name": "Electric guitar", "label": "Electric guitar", "role": "guitar", "confidence": 0.72},
        "guitar_2": {"name": "Acoustic guitar", "label": "Acoustic guitar", "role": "guitar", "confidence": 0.61},
        "piano": {"name": "Piano", "label": "Piano", "role": "piano", "confidence": 0.79},
        "ambience": {"name": "Ambience", "label": "Ambience", "role": "ambience", "confidence": 1.0},
    }
    scene, _ = generate_initial_scene(
        {
            "vocals": vocals,
            "drums": drums,
            "bass": bass,
            "guitar": gtr_1,
            "guitar_2": gtr_2,
            "piano": piano,
            "ambience": amb,
        },
        sample_rate=sr,
        object_metadata=meta,
    )

    v = scene.get_object("vocals")
    d = scene.get_object("drums")
    b = scene.get_object("bass")
    g1 = scene.get_object("guitar")
    g2 = scene.get_object("guitar_2")
    p = scene.get_object("piano")
    a = scene.get_object("ambience")
    assert v and d and b and g1 and g2 and p and a

    assert v.position.z < 0 and v.position.y > 0
    assert d.size > b.size
    assert b.position.y < v.position.y
    # Two guitars must sit on opposite sides at roughly 40-60 degrees
    sph_g1 = cartesian_to_spherical(g1.position.x, g1.position.y, g1.position.z)
    sph_g2 = cartesian_to_spherical(g2.position.x, g2.position.y, g2.position.z)
    assert 40.0 <= abs(sph_g1.azimuth_deg) <= 60.0
    assert 40.0 <= abs(sph_g2.azimuth_deg) <= 60.0
    assert g1.position.x * g2.position.x < 0
    # Ambience has low gain & large spread size
    assert a.gain < 0.7
    assert a.size > 0.9
    # Confidence persisted
    assert g1.confidence == pytest.approx(0.72)


def test_cache_key_and_metadata_include_all_parity_settings(tmp_path: Path) -> None:
    base = _cache_key(
        "abcdef01234567890000", "htdemucs_6s", True, 30,
        segment_seconds=5, overlap=0.1, shifts=0, residual_groups=3,
    )
    diff_seg = _cache_key(
        "abcdef01234567890000", "htdemucs_6s", True, 30,
        segment_seconds=4, overlap=0.1, shifts=0, residual_groups=3,
    )
    diff_ov = _cache_key(
        "abcdef01234567890000", "htdemucs_6s", True, 30,
        segment_seconds=5, overlap=0.25, shifts=0, residual_groups=3,
    )
    diff_sh = _cache_key(
        "abcdef01234567890000", "htdemucs_6s", True, 30,
        segment_seconds=5, overlap=0.1, shifts=1, residual_groups=3,
    )
    diff_rg = _cache_key(
        "abcdef01234567890000", "htdemucs_6s", True, 30,
        segment_seconds=5, overlap=0.1, shifts=0, residual_groups=2,
    )
    assert len({base, diff_seg, diff_ov, diff_sh, diff_rg}) == 5

    sr = 44100
    t = np.arange(int(sr * 1.2), dtype=np.float32) / sr
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 550 * t)], axis=1)
    wav = tmp_path / "parity.wav"
    sf.write(str(wav), stereo, sr, subtype="FLOAT")

    res = separate_song(
        wav,
        cache_root=tmp_path / "cache",
        preview=True,
        segment_seconds=4,
        overlap=0.05,
        shifts=1,
        residual_groups=2,
        backend_fn=_fake_stage1_backend,
        tagger_fn=_fake_tagger,
    )
    assert res.segment_seconds == 4
    assert res.overlap == pytest.approx(0.05)
    assert res.shifts == 1
    assert res.residual_groups == 2
    assert res.cached is False

    import json
    meta = json.loads((res.cache_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["segment_seconds"] == 4
    assert meta["overlap"] == pytest.approx(0.05)
    assert meta["shifts"] == 1
    assert meta["residual_groups"] == 2

    # Different overlap MUST miss cache and produce a new cache_key
    res2 = separate_song(
        wav,
        cache_root=tmp_path / "cache",
        preview=True,
        segment_seconds=4,
        overlap=0.25,
        shifts=1,
        residual_groups=2,
        backend_fn=_fake_stage1_backend,
        tagger_fn=_fake_tagger,
    )
    assert res2.cached is False
    assert res2.cache_key != res.cache_key


def test_panns_threshold_025_and_demucs_stems_keep_basic_type(tmp_path: Path) -> None:
    from auralix.config import load_config

    cfg = load_config()
    assert cfg.ai.tagger_confidence_threshold == pytest.approx(0.25)

    # 0.228 is below the 0.25 default -> must fall back to the descriptive acoustic name
    weak = map_audioset_label(
        "Speech",
        0.228,
        fallback_label="High percussion layer",
        fallback_role="percussion",
    )
    assert weak.used_fallback is True
    assert weak.friendly_label == "High percussion layer"
    assert weak.role == "percussion"

    # 0.284 is at/above the 0.25 default -> must pass and use the mapped label
    strong = map_audioset_label(
        "Bass guitar",
        0.284,
        fallback_label="Bass",
        fallback_role="bass",
    )
    assert strong.used_fallback is False
    assert strong.friendly_label == "Bass guitar"
    assert strong.role == "bass"

    # All 5 Demucs Stage 1 stems MUST keep their basic type on low score or mismatched bleed
    dummy = np.zeros((44100, 2), dtype=np.float32)
    stage1 = [
        ("Vocals", "vocals"),
        ("Drums", "drums"),
        ("Bass", "bass"),
        ("Guitar", "guitar"),
        ("Piano", "piano"),
    ]
    for fb_label, fb_role in stage1:
        pred_low = label_audio_object(
            dummy,
            44100,
            fallback_label=fb_label,
            fallback_role=fb_role,
            tagger_fn=lambda _a, _sr: [("Speech", 0.228)],
            prefer_stem_role=True,
        )
        assert pred_low.friendly_label == fb_label
        assert pred_low.role == fb_role
        assert pred_low.used_fallback is True

        # Even high-confidence bleed from a different role must not override a Demucs stem
        pred_bleed = label_audio_object(
            dummy,
            44100,
            fallback_label=fb_label,
            fallback_role=fb_role,
            tagger_fn=lambda _a, _sr: [("Synthesizer" if fb_role != "synth" else "Speech", 0.90)],
            prefer_stem_role=True,
        )
        assert pred_bleed.friendly_label == fb_label
        assert pred_bleed.role == fb_role
        assert pred_bleed.used_fallback is True

    # Old cache saved with threshold=0.18 MUST miss cache so stale labels are refreshed
    import json

    sr = 44100
    t = np.arange(int(sr * 1.2), dtype=np.float32) / sr
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 550 * t)], axis=1)
    wav = tmp_path / "refresh.wav"
    sf.write(str(wav), stereo, sr, subtype="FLOAT")

    cache_root = tmp_path / "cache"
    res1 = separate_song(
        wav, cache_root=cache_root, preview=True, backend_fn=_fake_stage1_backend, tagger_fn=_fake_tagger
    )
    meta_path = res1.cache_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["tagger_confidence_threshold"] == pytest.approx(0.25)

    meta["tagger_confidence_threshold"] = 0.18
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res2 = separate_song(
        wav, cache_root=cache_root, preview=True, backend_fn=_fake_stage1_backend, tagger_fn=_fake_tagger
    )
    assert res2.cached is False


def test_lr_balance_nudges_azimuth() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    tone = 0.3 * np.sin(2 * np.pi * 1000 * t)
    left_biased = np.stack([tone, tone * 0.2], axis=1)
    right_biased = np.stack([tone * 0.2, tone], axis=1)

    m_l = analyze_stems({"vocals": left_biased}, sample_rate=sr)
    m_r = analyze_stems({"vocals": right_biased}, sample_rate=sr)
    s_l = place_stems(m_l).get_object("vocals")
    s_r = place_stems(m_r).get_object("vocals")
    assert s_l and s_r
    assert s_l.position.x < 0.0
    assert s_r.position.x > 0.0
