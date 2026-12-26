"""Run the 3-stage Phase 2 AI upmixing pipeline on a real song and print full report table.

Usage:
    python scripts/separate_demo.py path/to/song.mp3 --preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from auralix.ai.placement import generate_initial_scene
from auralix.ai.separator import separate_song


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 3-stage AI upmixing (htdemucs_6s -> HPSS/NMF -> PANNs) and save WAV objects."
    )
    parser.add_argument("input", type=Path, help="Input audio file (WAV/FLAC/MP3/OGG/M4A).")
    parser.add_argument("--preview", action="store_true", help="Process only first 30 seconds.")
    parser.add_argument("--force", action="store_true", help="Bypass disk cache.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--out-scene", type=Path, default=None, help="Where to save generated scene.json.")
    args = parser.parse_args()

    def on_progress(pct: float, msg: str) -> None:
        print(f"  [{pct:5.1f}%] {msg}", flush=True)

    try:
        res = separate_song(
            args.input,
            preview=args.preview,
            force=args.force,
            device=args.device,
            progress_cb=on_progress,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    scene, metrics = generate_initial_scene(
        res.stems,
        scene_name=f"AI Upmix — {res.source_filename}",
        sample_rate=res.sample_rate,
        object_metadata=res.object_metadata,
    )
    out_scene = args.out_scene or (res.cache_dir / "scene.json")
    scene.to_json(out_scene)

    print(f"\n[OK] Objects cached in: {res.cache_dir} (cached={res.cached}, device={res.device_used})")
    print(f"     Scene saved to:    {out_scene}")
    print(f"     Demucs Stage 1:    {res.stage1_elapsed_s:.2f} s")
    print(f"     Total elapsed:     {res.elapsed_s:.2f} s")
    print(f"     Peak GPU temp:     {f'{res.peak_gpu_temp_c:.1f} C' if res.peak_gpu_temp_c is not None else 'N/A'}")
    print(f"     Reconstruction SNR:{res.reconstruction_snr_db:6.2f} dB\n")

    header = f"{'Object Name':<22} | {'Detected Label':<22} | {'Conf':>5} | {'RMS':>7} | {'Position (x, y, z)':<24}"
    print(header)
    print("-" * len(header))
    for obj in scene.objects:
        m = metrics.get(obj.id)
        rms_val = m.rms if m else 0.0
        pos_str = f"({obj.position.x:+.2f}, {obj.position.y:+.2f}, {obj.position.z:+.2f})"
        print(
            f"{obj.name:<22} | {obj.label:<22} | {obj.confidence:>5.2f} | {rms_val:>7.4f} | {pos_str:<24}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
