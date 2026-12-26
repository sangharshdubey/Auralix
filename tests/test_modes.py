"""Tests for content-adaptive modes (Music, Film, Podcast) and dialogue DSP."""

from __future__ import annotations

import numpy as np
import pytest

from auralix.ai.modes import apply_mode_profile, detect_content_mode
from auralix.engine.dialogue import compute_ducking_envelope, enhance_dialogue_track
from auralix.engine.scene import AudioObject, AuralixScene, Vec3


def _sample_scene() -> AuralixScene:
    return AuralixScene(
        name="Mode Test",
        objects=[
            AudioObject(id="vocals", name="Vocals", role="vocals", position=Vec3(x=0.3, y=0.9, z=-1.5), gain=1.0),
            AudioObject(id="drums", name="Drums", role="drums", position=Vec3(x=0.0, y=0.3, z=-1.8), gain=1.0),
            AudioObject(id="bass", name="Bass", role="bass", position=Vec3(x=0.0, y=0.2, z=-1.3), gain=1.0),
            AudioObject(id="strings", name="Strings", role="strings", position=Vec3(x=-1.6, y=1.4, z=0.8), gain=0.9),
            AudioObject(id="ambience", name="Ambience", role="ambience", position=Vec3(x=0.0, y=1.0, z=2.2), gain=0.7),
        ],
    )


def test_detect_content_mode_podcast_film_music() -> None:
    podcast_metrics = {"vocals": {"relative_energy": 0.70}, "ambience": {"relative_energy": 0.15}}
    podcast_meta = {"vocals": {"role": "vocals", "raw_label": "Speech", "label": "Spoken voice"}}
    assert detect_content_mode(podcast_metrics, podcast_meta) == "podcast"

    film_metrics = {
        "vocals": {"relative_energy": 0.40},
        "strings": {"relative_energy": 0.35},
        "ambience": {"relative_energy": 0.25},
    }
    film_meta = {"vocals": {"role": "vocals", "raw_label": "Narration", "label": "Vocals"}}
    assert detect_content_mode(film_metrics, film_meta) == "film"

    music_metrics = {
        "vocals": {"relative_energy": 0.28},
        "drums": {"relative_energy": 0.32},
        "bass": {"relative_energy": 0.25},
    }
    assert detect_content_mode(music_metrics, None) == "music"


def test_detect_content_mode_high_vocal_ratio_without_label() -> None:
    metrics = {"vocals": {"relative_energy": 0.85}, "guitar": {"relative_energy": 0.10}}
    assert detect_content_mode(metrics) == "podcast"


def test_apply_mode_profile_settings_and_bed_assignment() -> None:
    base = _sample_scene()

    music = apply_mode_profile(base, "music")
    assert music.mode == "music"
    assert music.spatial_amount == pytest.approx(0.70)
    assert music.dialogue_enhance == pytest.approx(0.0)
    assert music.dynamic_widening is True
    assert music.room.enabled is False
    assert music.get_object("ambience").kind == "bed"
    assert music.get_object("bass").distance_zone == "off"
    assert music.get_object("vocals").distance_zone == "near"
    assert music.get_object("strings").distance_zone == "far"
    assert music.get_object("strings").divergence == pytest.approx(0.15)
    assert music.get_object("vocals").position.y < base.get_object("vocals").position.y

    film = apply_mode_profile(base, "film")
    assert film.mode == "film"
    assert film.room.enabled is True
    assert film.spatial_amount == pytest.approx(0.85)
    assert film.dialogue_enhance == pytest.approx(0.45)
    assert film.get_object("vocals").position.x == pytest.approx(0.0, abs=1e-3)
    assert film.get_object("strings").divergence >= 0.22

    podcast = apply_mode_profile(base, "podcast")
    assert podcast.mode == "podcast"
    assert podcast.room.enabled is True
    assert podcast.room.wet_mix == pytest.approx(0.05)
    assert podcast.dialogue_enhance == pytest.approx(0.80)
    assert podcast.dynamic_widening is False
    assert podcast.get_object("ambience").gain <= 0.35
    assert podcast.get_object("strings").gain <= 0.65
    assert podcast.get_object("vocals").gain >= 1.05


def test_enhance_dialogue_track_lifts_presence_band() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    # Mix of 40 Hz rumble and 3 kHz consonant tone
    rumble = 0.25 * np.sin(2.0 * np.pi * 40.0 * t)
    consonant = 0.25 * np.sin(2.0 * np.pi * 3000.0 * t)
    stereo = np.stack([rumble + consonant, rumble + consonant], axis=1)

    bypassed = enhance_dialogue_track(stereo, sr, amount=0.0)
    assert np.allclose(bypassed, stereo)

    enhanced = enhance_dialogue_track(stereo, sr, amount=1.0)

    def _band_rms(sig: np.ndarray, f_lo: float, f_hi: float) -> float:
        spec = np.abs(np.fft.rfft(sig[:, 0]))
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.sqrt(np.mean(spec[mask] ** 2)))

    assert _band_rms(enhanced, 2500.0, 3500.0) > _band_rms(stereo, 2500.0, 3500.0) * 1.25
    assert _band_rms(enhanced, 20.0, 60.0) < _band_rms(stereo, 20.0, 60.0) * 0.75


def test_compute_ducking_envelope_attenuates_under_speech() -> None:
    sr = 44100
    total = sr * 2
    speech = np.zeros((total, 2), dtype=np.float64)
    # Second half contains strong speech-like tone; first half is silent
    t = np.arange(sr, dtype=np.float64) / sr
    burst = 0.6 * np.sin(2.0 * np.pi * 600.0 * t)
    speech[sr:, 0] = burst
    speech[sr:, 1] = burst

    env = compute_ducking_envelope(speech, total, sr, amount=1.0, max_duck_db=6.0)
    assert env.shape == (total,)
    assert np.all(env <= 1.0 + 1e-12)
    # Quiet region stays near unity; active speech region ducks significantly
    assert float(np.mean(env[: sr // 2])) > 0.99
    assert float(np.mean(env[sr + sr // 4 : total - sr // 4])) < 0.60
