"""Generates the private Kaggle GPU notebook script that runs the EXACT local Auralix engine."""

from __future__ import annotations

import json
from pathlib import Path


def build_runner_script_source() -> str:
    """Return Python script source executed inside the private Kaggle GPU kernel.

    Design invariants:
      - Does NOT force local torch/torchaudio versions onto Kaggle (preserves Kaggle's
        CUDA-matched PyTorch build).
      - Installs only lightweight output-affecting packages if missing.
      - Imports and executes the EXACT packaged ``auralix.ai.separator.separate_song``.
      - Writes ``/kaggle/working/result_manifest.json`` with SHA-256 checksums,
        byte sizes, ``engine_version``, ``job_key``, and actual runtime package versions.
    """
    return '''"""Auralix Cloud Mode (Kaggle) batch runner — Phase 1: stem separation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")


def _find_dir_with(filename: str) -> Path:
    for p in INPUT_ROOT.rglob(filename):
        return p.parent
    raise FileNotFoundError(f"Could not find '{filename}' inside {INPUT_ROOT}.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _install_compatible_deps(req_file: Path) -> None:
    """Install only missing lightweight/output-affecting deps without replacing torch."""
    needed = [
        "demucs==4.0.1",
        "dora-search",
        "einops",
        "julius",
        "openunmix",
        "treetable",
        "sofar",
        "pyloudnorm",
        "soundfile",
        "panns-inference",
        "torchlibrosa",
    ]
    if req_file.is_file():
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.lower().startswith(("torch==", "torchaudio==")):
                continue
            if line not in needed:
                needed.append(line)

    # --no-deps for demucs so Kaggle's pre-installed CUDA torch/torchaudio stay untouched
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "demucs==4.0.1"])
    rest = [pkg for pkg in needed if not pkg.lower().startswith("demucs==")]
    if rest:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *rest])


def _collect_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "torchaudio",
        "demucs",
        "numpy",
        "scipy",
        "soundfile",
        "sofar",
        "librosa",
        "scikit-learn",
        "pyloudnorm",
        "pydantic",
    )
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    try:
        import torch
        versions["cuda_available"] = str(torch.cuda.is_available())
        versions["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        versions["cuda_available"] = "false"
        versions["gpu_name"] = "none"
    return versions


def main() -> None:
    t0 = time.perf_counter()
    engine_dir = _find_dir_with("engine_manifest.json")
    job_dir = _find_dir_with("job.json")

    engine_manifest = json.loads((engine_dir / "engine_manifest.json").read_text(encoding="utf-8"))
    job_spec = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))

    if not job_spec.get("skip_pip_install", False):
        _install_compatible_deps(engine_dir / "requirements-kaggle.txt")

    # Kaggle may store nested subdirectories either extracted or as .zip archives
    import shutil
    import zipfile
    import_root = engine_dir
    if not (engine_dir / "auralix").is_dir():
        unpacked = WORK_DIR / "engine_unpacked"
        if unpacked.exists():
            shutil.rmtree(unpacked)
        unpacked.mkdir(parents=True, exist_ok=True)
        for item in engine_dir.iterdir():
            if item.suffix.lower() == ".zip":
                with zipfile.ZipFile(item, "r") as zf:
                    zf.extractall(unpacked / item.stem)
            elif item.is_file():
                shutil.copy2(item, unpacked / item.name)
        import_root = unpacked
        if not (import_root / "auralix").is_dir():
            # Fallback: copy auralix folder if nested one level deeper
            found = list(import_root.rglob("separator.py"))
            if found:
                import_root = found[0].parents[2]

    sys.path.insert(0, str(import_root))
    from auralix.ai.separator import separate_song

    audio_path = job_dir / str(job_spec["input_filename"])
    # Store Demucs/pipeline scratch cache under /tmp so Kaggle only outputs outputs/ + result_manifest.json
    cache_root = Path("/tmp/auralix_cache")
    out_dir = WORK_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    res = separate_song(
        audio_path,
        cache_root=cache_root,
        preview=bool(job_spec.get("preview", False)),
        preview_seconds=int(job_spec.get("preview_seconds", 30)),
        model_name=str(job_spec.get("model_name", "htdemucs_6s")),
        segment_seconds=int(job_spec.get("segment_seconds", 5)),
        overlap=float(job_spec.get("overlap", 0.1)),
        shifts=int(job_spec.get("shifts", 0)),
        residual_groups=int(job_spec.get("residual_groups", 3)),
        device="auto",
        force=True,
    )

    files_meta: dict[str, dict[str, object]] = {}
    for stem_id, stem_path in res.stems.items():
        dst = out_dir / f"{stem_id}.wav"
        dst.write_bytes(Path(stem_path).read_bytes())
        rel = f"outputs/{dst.name}"
        files_meta[rel] = {
            "sha256": _sha256(dst),
            "size_bytes": dst.stat().st_size,
            "stem_id": stem_id,
        }

    meta_dst = out_dir / "metadata.json"
    meta_dst.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    files_meta["outputs/metadata.json"] = {
        "sha256": _sha256(meta_dst),
        "size_bytes": meta_dst.stat().st_size,
    }

    manifest = {
        "engine_version": engine_manifest["engine_version"],
        "job_key": job_spec["job_key"],
        "kind": job_spec.get("kind", "separate"),
        "device_used": res.device_used,
        "segment_seconds": res.segment_seconds,
        "overlap": res.overlap,
        "shifts": res.shifts,
        "residual_groups": res.residual_groups,
        "duration_s": res.duration_s,
        "sample_rate": res.sample_rate,
        "reconstruction_snr_db": res.reconstruction_snr_db,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "runtime_versions": _collect_versions(),
        "files": files_meta,
    }
    (WORK_DIR / "result_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Auralix Cloud] Done in {manifest['elapsed_s']}s | SNR={res.reconstruction_snr_db} dB")


if __name__ == "__main__":
    main()
'''


def stage_kernel_bundle(
    kernel_dir: Path,
    *,
    kernel_slug: str,
    title: str,
    engine_dataset_slug: str,
    job_dataset_slug: str,
    machine_shape: str = "NvidiaTeslaT4",
    enable_internet: bool = True,
) -> Path:
    """Write ``run_auralix.py`` and private GPU ``kernel-metadata.json``."""
    out = Path(kernel_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_auralix.py").write_text(build_runner_script_source(), encoding="utf-8")

    meta = {
        "id": kernel_slug,
        "title": title,
        "code_file": "run_auralix.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": bool(enable_internet),
        "machine_shape": machine_shape,
        "dataset_sources": [engine_dataset_slug, job_dataset_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
