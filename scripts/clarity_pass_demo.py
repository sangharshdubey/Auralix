"""Generate 3 loudness-matched 30-second Clarity Pass comparison renders & print table.

Outputs saved to data/clarity/:
  - 01_original.wav        (30s original stereo, -1 dBTP ceiling)
  - 02_auralix_before.wav  (old engine: raw KEMAR, mono collapse, no LF bypass, room 0.22)
  - 03_auralix_after.wav   (Clarity Pass: DF-EQ, LR4 150Hz bypass, stereo width, air >4m, blend 0.7)

Usage:
    python scripts/clarity_pass_demo.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from auralix.ai.separator import load_audio_for_separation
from auralix.config import load_config
from auralix.engine.clarity import analyze_clarity_metrics, match_loudness, true_peak_limit
from auralix.engine.hrtf import load_hrtf
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AuralixScene, RoomConfig


def _print_table(orig_m, before_m, after_m) -> None:
    print("\n=== Clarity Pass: Objective Before / After Table (30s Ashke.mp3) ===")
    header = f"{'Metric':<24} | {'Original':>10} | {'Before':>10} | {'After':>10} | {'Δ Before':>9} | {'Δ After':>9}"
    print(header)
    print("-" * len(header))

    rows = [
        ("Integrated LUFS", orig_m.lufs, before_m.lufs, after_m.lufs, " LU"),
        ("True Peak (dBTP)", orig_m.true_peak_dbtp, before_m.true_peak_dbtp, after_m.true_peak_dbtp, " dB"),
        ("Spectral Centroid (Hz)", orig_m.spectral_centroid_hz, before_m.spectral_centroid_hz, after_m.spectral_centroid_hz, " Hz"),
        ("Low Band (20-250 Hz)", orig_m.low_db, before_m.low_db, after_m.low_db, " dB"),
        ("Mid Band (250-4k Hz)", orig_m.mid_db, before_m.mid_db, after_m.mid_db, " dB"),
        ("High Band (4k-Nyq)", orig_m.high_db, before_m.high_db, after_m.high_db, " dB"),
        ("Air Band (4-16 kHz)", orig_m.air_db, before_m.air_db, after_m.air_db, " dB"),
    ]
    for label, o, b, a, unit in rows:
        fmt = ".0f" if unit == " Hz" else ".2f"
        db_b = f"{b - o:+{fmt}}"
        db_a = f"{a - o:+{fmt}}"
        print(f"{label:<24} | {o:>10{fmt}} | {b:>10{fmt}} | {a:>10{fmt}} | {db_b:>9} | {db_a:>9}")


def main() -> int:
    cfg = load_config()
    repo = cfg.repo_root
    src_mp3 = repo / "data" / "projects" / "4cbdd3340374" / "source.mp3"
    cache_dir = repo / "data" / "cache" / "b1a3c08fde277184_htdemucs_6s_p30s_v2"
    out_dir = repo / "data" / "clarity"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_mp3.is_file() or not (cache_dir / "scene.json").is_file():
        raise FileNotFoundError(
            "Expected cached 30s Ashke.mp3 preview in data/cache/b1a3c08fde277184_htdemucs_6s_p30s_v2/."
        )

    orig_stereo, sr, _, _ = load_audio_for_separation(src_mp3, target_sr=44100, preview=True, preview_seconds=30.0)
    orig_limited = true_peak_limit(orig_stereo.astype(np.float64), target_dbtp=-1.0, sample_rate=sr)

    scene_base = AuralixScene.from_json(cache_dir / "scene.json")
    sources: dict[str, np.ndarray] = {}
    for obj in scene_base.objects:
        wav_path = cache_dir / f"{obj.id}.wav"
        if wav_path.is_file():
            data, _ = sf.read(str(wav_path), dtype="float64", always_2d=True)
            sources[obj.id] = data

    # 1. BEFORE the Clarity Pass (raw KEMAR, mono collapse, no LF bypass, air LPF from 1m -> 3kHz, room 0.22)
    hrtf_raw = load_hrtf(cfg.default_hrtf_path, target_sr=sr, diffuse_field_eq=False)
    scene_before = scene_base.model_copy(
        update={
            "spatial_amount": 1.0,
            "room": RoomConfig(enabled=True, size=0.45, damping=0.5, wet_mix=0.22),
        }
    )
    ren_before = BinauralRenderer(
        hrtf=hrtf_raw,
        config=RendererConfig(
            sample_rate=sr,
            block_size=cfg.audio.block_size,
            lf_bypass_enabled=False,
            preserve_stereo=False,
            air_absorption_enabled=True,
            air_absorption_start_m=1.0,
            air_absorption_cutoff_near_hz=18000.0,
            air_absorption_cutoff_far_hz=3000.0,
            air_absorption_max_distance_m=15.0,
            normalize_output=False,
            loudness_match=False,
        ),
    )
    before_raw = ren_before.render_scene(scene_before, sources)
    before_raw = before_raw[: len(orig_limited)]
    before_matched = match_loudness(before_raw, orig_limited, sample_rate=sr, target_dbtp=-1.0)

    # 2. AFTER the Clarity Pass (DF-EQ +1 dB shelf, LR4 150 Hz bypass, stereo width, air >4m, room 0.10 optional, blend 0.7)
    hrtf_eq = load_hrtf(
        cfg.default_hrtf_path,
        target_sr=sr,
        diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
        high_shelf_db=cfg.hrtf.high_shelf_db,
    )
    scene_after = scene_base.model_copy(
        update={
            "spatial_amount": cfg.audio.spatial_amount_default,
            "room": RoomConfig(enabled=False, size=0.45, damping=0.5, wet_mix=0.10),
        }
    )
    ren_after = BinauralRenderer(
        hrtf=hrtf_eq,
        config=RendererConfig(
            sample_rate=sr,
            block_size=cfg.audio.block_size,
            lf_bypass_enabled=True,
            lf_crossover_hz=cfg.audio.lf_crossover_hz,
            preserve_stereo=True,
            air_absorption_enabled=True,
            air_absorption_start_m=cfg.audio.air_absorption_start_m,
            air_absorption_cutoff_near_hz=cfg.audio.air_absorption_cutoff_near_hz,
            air_absorption_cutoff_far_hz=cfg.audio.air_absorption_cutoff_far_hz,
            air_absorption_max_distance_m=cfg.audio.air_absorption_max_distance_m,
            true_peak_limit_dbtp=cfg.audio.true_peak_limit_dbtp,
            normalize_output=True,
            loudness_match=True,
        ),
    )
    after_matched = ren_after.render_scene(scene_after, sources, reference_stereo=orig_limited)
    after_matched = after_matched[: len(orig_limited)]

    # Save all 3 loudness-matched WAVs
    p_orig = out_dir / "01_original.wav"
    p_before = out_dir / "02_auralix_before.wav"
    p_after = out_dir / "03_auralix_after.wav"
    sf.write(str(p_orig), orig_limited, sr, subtype="PCM_24")
    sf.write(str(p_before), before_matched, sr, subtype="PCM_24")
    sf.write(str(p_after), after_matched, sr, subtype="PCM_24")

    m_orig = analyze_clarity_metrics(orig_limited, sr)
    m_before = analyze_clarity_metrics(before_matched, sr)
    m_after = analyze_clarity_metrics(after_matched, sr)
    _print_table(m_orig, m_before, m_after)

    print(f"\n[OK] Saved 3 comparison WAVs in: {out_dir}")
    print(f"     1. {p_orig.name}")
    print(f"     2. {p_before.name}")
    print(f"     3. {p_after.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
