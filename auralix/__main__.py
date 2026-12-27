"""Command-line interface for Auralix Phase 1 core spatial renderer.

Usage:
    python -m auralix input.wav --out output.wav --scene scene.json
"""

from __future__ import annotations

import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from auralix.config import load_config
from auralix.engine.eq_math import default_tuning_for_preset
from auralix.engine.hrtf import load_hrtf
from auralix.engine.output_tuning import render_scene_for_output
from auralix.engine.renderer import RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, Vec3


def _resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    factor = gcd(src_sr, dst_sr)
    return resample_poly(audio, dst_sr // factor, src_sr // factor, axis=0)


def _find_hrtf_file(explicit: Path | None) -> Path:
    cfg = load_config()
    if explicit is not None:
        return explicit
    default = cfg.default_hrtf_path
    if default.is_file():
        return default
    # Fallback to any downloaded SOFA file inside data/hrtf/
    if cfg.paths.hrtf_dir.is_dir():
        candidates = sorted(cfg.paths.hrtf_dir.glob("*.sofa"))
        if candidates:
            return candidates[0]
    return default


def _build_default_scene(sample_rate: int) -> AuralixScene:
    """Fallback single-object scene when --scene is omitted."""
    return AuralixScene(
        name="CLI Default (Front Center)",
        sample_rate=sample_rate,
        objects=[
            AudioObject(
                id="source",
                name="Input Audio",
                position=Vec3(x=0.0, y=0.0, z=-1.5),
                gain=1.0,
                size=0.0,
            )
        ],
    )


def _map_audio_to_objects(
    scene: AuralixScene,
    audio: np.ndarray,
    stems_dir: Path | None,
    target_sr: int,
) -> dict[str, np.ndarray]:
    """Bind audio waveforms to scene object IDs.

    Priority:
      1. If ``--stems-dir`` is provided, load ``<object.id>.wav`` per object.
      2. If scene has 1 object, map the input file directly to that object.
      3. If scene has 2 objects and input is stereo, split Left/Right channels.
      4. Otherwise, map the input file to the first active object (or warn).
    """
    if stems_dir is not None:
        mapping: dict[str, np.ndarray] = {}
        for obj in scene.objects:
            stem_file = stems_dir / f"{obj.id}.wav"
            if stem_file.is_file():
                data, sr = sf.read(str(stem_file), dtype="float64", always_2d=True)
                mapping[obj.id] = _resample_audio(data, sr, target_sr)
        if not mapping:
            raise FileNotFoundError(f"No matching stem WAV files found in '{stems_dir}'.")
        return mapping

    if len(scene.objects) == 1:
        return {scene.objects[0].id: audio}

    if len(scene.objects) == 2 and audio.ndim == 2 and audio.shape[1] >= 2:
        return {
            scene.objects[0].id: audio[:, 0],
            scene.objects[1].id: audio[:, 1],
        }

    # For multi-object scenes with a single input file, assign mono/stereo mix
    # to every object only if explicitly named 'source', otherwise warn and bind first.
    print(
        f"[WARN] Scene has {len(scene.objects)} objects but only one input WAV was given; "
        f"assigning input audio to '{scene.objects[0].id}'. "
        "Pass --stems-dir to map separate WAV stems.",
        file=sys.stderr,
    )
    return {scene.objects[0].id: audio}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="auralix",
        description="Render spatialized binaural headphone audio from an Auralix scene.",
    )
    parser.add_argument("input", type=Path, help="Path to input WAV/FLAC audio file.")
    parser.add_argument("--out", required=True, type=Path, help="Output binaural WAV path.")
    parser.add_argument("--scene", type=Path, default=None, help="Auralix scene JSON file.")
    parser.add_argument("--hrtf", type=Path, default=None, help="Path to SOFA HRTF file.")
    parser.add_argument(
        "--stems-dir",
        type=Path,
        default=None,
        help="Optional directory of per-object WAV stems (<object_id>.wav).",
    )
    parser.add_argument(
        "--block-size", type=int, default=None, help="Overlap-add FFT block size (samples)."
    )
    parser.add_argument(
        "--interp",
        choices=["nearest", "idw"],
        default=None,
        help="HRTF interpolation mode (default from config.yaml).",
    )
    parser.add_argument(
        "--output-preset",
        choices=["headphones", "earbuds", "speakers"],
        default=None,
        help="Override scene output preset ('speakers' skips HRTF and uses stereo panning).",
    )
    parser.add_argument(
        "--no-output-eq",
        action="store_true",
        help="Exclude output EQ from exported WAV while keeping output path and limiter.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config()

    if not args.input.is_file():
        print(f"[ERROR] Input audio file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        audio, src_sr = sf.read(str(args.input), dtype="float64", always_2d=True)
    except Exception as exc:
        print(f"[ERROR] Could not read audio file '{args.input}': {exc}", file=sys.stderr)
        return 1

    if audio.shape[0] == 0:
        print(f"[ERROR] Input audio file is empty: {args.input}", file=sys.stderr)
        return 1

    scene = AuralixScene.from_json(args.scene) if args.scene else _build_default_scene(src_sr)
    if not scene.objects:
        print("[ERROR] Scene contains no audio objects.", file=sys.stderr)
        return 1

    if args.output_preset:
        scene = scene.model_copy(
            update={"output_tuning": default_tuning_for_preset(args.output_preset)}
        )
    include_eq = False if args.no_output_eq else None
    is_speakers = scene.output_tuning.preset == "speakers"

    hrtf = None
    if not is_speakers:
        hrtf_path = _find_hrtf_file(args.hrtf)
        try:
            hrtf = load_hrtf(
                hrtf_path,
                target_sr=src_sr,
                diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
                high_shelf_db=cfg.hrtf.high_shelf_db,
            )
        except Exception as exc:
            print(f"[ERROR] Could not load HRTF dataset: {exc}", file=sys.stderr)
            return 1

    sources = _map_audio_to_objects(scene, audio, args.stems_dir, src_sr)

    reference_stereo = audio if audio.ndim == 2 else np.stack([audio, audio], axis=1)
    renderer_cfg = RendererConfig(
        sample_rate=src_sr,
        block_size=args.block_size or cfg.audio.block_size,
        interpolation=args.interp or cfg.hrtf.interpolation,
        idw_neighbors=cfg.hrtf.idw_neighbors,
        reference_distance_m=cfg.audio.reference_distance_m,
        min_distance_m=cfg.audio.min_distance_m,
        lf_bypass_enabled=True,
        lf_crossover_hz=cfg.audio.lf_crossover_hz,
        preserve_stereo=True,
        air_absorption_enabled=cfg.audio.air_absorption_enabled,
        air_absorption_start_m=cfg.audio.air_absorption_start_m,
        air_absorption_cutoff_near_hz=cfg.audio.air_absorption_cutoff_near_hz,
        air_absorption_cutoff_far_hz=cfg.audio.air_absorption_cutoff_far_hz,
        air_absorption_max_distance_m=cfg.audio.air_absorption_max_distance_m,
        target_peak=cfg.audio.target_peak,
        true_peak_limit_dbtp=cfg.audio.true_peak_limit_dbtp,
        headroom_lufs=cfg.audio.headroom_lufs,
        normalize_output=True,
        loudness_match=(scene.loudness_mode == "match"),
    )

    t0 = time.perf_counter()
    output = render_scene_for_output(
        scene=scene,
        sources=sources,
        hrtf=hrtf,
        config=renderer_cfg,
        reference_stereo=reference_stereo,
        include_eq=include_eq,
    )
    elapsed = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), output, src_sr, subtype="PCM_24")

    duration_s = len(output) / float(src_sr)
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    print(f"[OK] Rendered WAV: {args.out}")
    if hrtf is not None:
        print(f"     Output:   {scene.output_tuning.preset} | HRTF: {hrtf.name} ({hrtf.num_positions} pos)")
    else:
        print(f"     Output:   speakers | Stereo Pan (no HRTF)")
    print(f"     Scene:    {scene.name} ({len(scene.active_objects())} active object(s))")
    print(f"     Duration: {duration_s:.2f} s @ {src_sr} Hz | Peak: {peak:.4f} | Time: {elapsed:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
