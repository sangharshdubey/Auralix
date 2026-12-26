"""Benchmark script measuring Auralix DSP, AI separation, and head-tracking metrics.

Measures and logs:
  - Binaural renderer processing time per minute of audio & Real-Time Factor (RTF)
  - Binaural renderer + Room simulation processing time per minute & RTF
  - Demucs htdemucs separation time per minute & RTF (CUDA or CPU)
  - Head-tracking inverse rotation + One Euro filter per-update CPU latency

Results are printed cleanly and written to docs/benchmarks.json.
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from auralix.ai.separator import separate_song
from auralix.config import load_config
from auralix.engine.head_tracking import HeadPose, HeadPoseSmoother, rotate_soundfield_inverse
from auralix.engine.hrtf import load_hrtf
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, RoomConfig, Vec3


def _build_4obj_scene(sample_rate: int, room_enabled: bool) -> AuralixScene:
    return AuralixScene(
        name="Benchmark 4-Stem Scene",
        sample_rate=sample_rate,
        room=RoomConfig(enabled=room_enabled, size=0.45, damping=0.5, wet_mix=0.22),
        objects=[
            AudioObject(id="vocals", name="Vocals", position=Vec3(x=0.0, y=0.34, z=-1.56), size=0.18),
            AudioObject(id="drums", name="Drums", position=Vec3(x=0.0, y=-0.33, z=-1.87), size=0.62),
            AudioObject(id="bass", name="Bass", position=Vec3(x=0.0, y=-0.42, z=-1.28), size=0.08),
            AudioObject(id="other", name="Other", position=Vec3(x=-1.36, y=0.3, z=1.62), size=0.80),
        ],
    )


def main() -> int:
    cfg = load_config()
    sr = cfg.audio.sample_rate
    duration_s = 10.0
    rng = np.random.default_rng(42)

    print(f"Running Auralix benchmarks ({duration_s:.0f}s synthetic 4-stem audio @ {sr} Hz)...")
    stems = {
        name: rng.standard_normal(int(sr * duration_s)).astype(np.float64) * 0.15
        for name in ("vocals", "drums", "bass", "other")
    }

    hrtf = load_hrtf(cfg.default_hrtf_path, target_sr=sr)
    renderer = BinauralRenderer(hrtf=hrtf, config=RendererConfig(sample_rate=sr, block_size=cfg.audio.block_size))

    # 1. Dry 4-stem binaural render (average of 3 runs)
    dry_scene = _build_4obj_scene(sr, room_enabled=False)
    dry_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = renderer.render_scene(dry_scene, stems)
        dry_times.append(time.perf_counter() - t0)
    dry_avg = float(np.mean(dry_times))
    dry_rtf = dry_avg / duration_s
    dry_per_min = dry_rtf * 60.0

    # 2. 4-stem binaural render + room simulation
    room_scene = _build_4obj_scene(sr, room_enabled=True)
    room_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = renderer.render_scene(room_scene, stems)
        room_times.append(time.perf_counter() - t0)
    room_avg = float(np.mean(room_times))
    room_rtf = room_avg / duration_s
    room_per_min = room_rtf * 60.0

    # 3. Head-tracking inverse rotation + One Euro filter latency (10,000 updates)
    smoother = HeadPoseSmoother()
    n_iters = 10_000
    t0 = time.perf_counter()
    for i in range(n_iters):
        pose = smoother.update(
            HeadPose(yaw_deg=15.0 * np.sin(i * 0.02), pitch_deg=5.0, roll_deg=1.0),
            i / 30.0,
        )
        _ = rotate_soundfield_inverse((0.0, 0.3, -1.6), pose)
    ht_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ht_us_per_update = (ht_elapsed_ms * 1000.0) / n_iters

    # 4. Real Demucs htdemucs separation (10s stereo clip)
    device_used = "unavailable"
    gpu_name = None
    sep_elapsed_s = None
    sep_rtf = None
    sep_per_min = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
        with tempfile.TemporaryDirectory(prefix="auralix_bench_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            test_wav = tmp_path / "bench_stereo.wav"
            stereo = np.stack([stems["vocals"] + stems["bass"], stems["drums"] + stems["other"]], axis=1)
            sf.write(str(test_wav), stereo, sr)
            t0 = time.perf_counter()
            res = separate_song(
                test_wav,
                cache_root=tmp_path / "cache",
                force=True,
                preview=False,
            )
            sep_elapsed_s = time.perf_counter() - t0
            device_used = res.device_used
            sep_rtf = sep_elapsed_s / duration_s
            sep_per_min = sep_rtf * 60.0
    except Exception as exc:
        print(f"  [WARN] Demucs benchmark skipped: {exc}")

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_name": gpu_name,
        "hrtf_file": cfg.default_hrtf_path.name,
        "sample_rate": sr,
        "block_size": cfg.audio.block_size,
        "clip_duration_s": duration_s,
        "binaural_dry": {
            "avg_elapsed_s": round(dry_avg, 4),
            "rtf": round(dry_rtf, 4),
            "sec_per_min_audio": round(dry_per_min, 2),
        },
        "binaural_with_room": {
            "avg_elapsed_s": round(room_avg, 4),
            "rtf": round(room_rtf, 4),
            "sec_per_min_audio": round(room_per_min, 2),
        },
        "head_tracking_dsp": {
            "iterations": n_iters,
            "us_per_update": round(ht_us_per_update, 2),
            "ms_per_update": round(ht_us_per_update / 1000.0, 5),
        },
        "demucs_separation": {
            "model": cfg.ai.model_name,
            "segment_seconds": cfg.ai.segment_seconds,
            "device": device_used,
            "elapsed_s": round(sep_elapsed_s, 3) if sep_elapsed_s is not None else None,
            "rtf": round(sep_rtf, 4) if sep_rtf is not None else None,
            "sec_per_min_audio": round(sep_per_min, 2) if sep_per_min is not None else None,
        },
    }

    out_path = cfg.repo_root / "docs" / "benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Auralix Benchmark Summary ===")
    print(f"Dry 4-stem binaural : {dry_avg:.3f}s for {duration_s:.0f}s | RTF={dry_rtf:.4f} | {dry_per_min:.2f}s per min")
    print(f"With room reverb    : {room_avg:.3f}s for {duration_s:.0f}s | RTF={room_rtf:.4f} | {room_per_min:.2f}s per min")
    print(f"Head-tracking math  : {ht_us_per_update:.2f} us / update ({ht_us_per_update/1000:.4f} ms)")
    if sep_elapsed_s is not None:
        print(
            f"Demucs ({device_used.upper():4s})       : {sep_elapsed_s:.2f}s for {duration_s:.0f}s "
            f"| RTF={sep_rtf:.3f} | {sep_per_min:.1f}s per min"
        )
    print(f"[OK] Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
