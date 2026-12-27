"""Allowlist dataset packager, engine version hashing, and SHA-256 verification.

Security invariants:
  - Uses an explicit file allowlist (only ``auralix/**/*.py``, ``config.yaml``,
    active HRTF ``.sofa``, song audio, and job metadata).
  - Defensive secret guard raises immediately if any path touches credentials
    (``kaggle.json``, ``access_token``, ``.env``, ``.kaggle``, private keys).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Packages whose version affects separation / DSP output (recorded locally and on Kaggle).
# Note: torch & torchaudio are NOT forced onto Kaggle so Kaggle keeps its CUDA-matched build;
# their actual runtime versions are recorded inside result_manifest.json.
OUTPUT_AFFECTING_PACKAGES: tuple[str, ...] = (
    "demucs",
    "numpy",
    "scipy",
    "soundfile",
    "sofar",
    "pyloudnorm",
    "librosa",
    "scikit-learn",
    "pydantic",
    "PyYAML",
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        "kaggle.json",
        "access_token",
        ".env",
        ".env.local",
        "credentials.json",
        "secrets.json",
    }
)
FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".key", ".pem", ".p12", ".pfx"})


@dataclass(frozen=True)
class EngineManifest:
    engine_version: str
    hrtf_filename: str
    hrtf_sha256: str
    pinned_packages: dict[str, str]
    code_file_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def assert_safe_to_package(path: Path) -> None:
    """Abort immediately if a path looks like a credential or secret file."""
    lower_parts = [p.lower() for p in path.parts]
    if ".kaggle" in lower_parts:
        raise ValueError(f"Refusing to package credential path: '{path.name}'.")
    name = path.name.lower()
    if name in FORBIDDEN_FILENAMES or name.startswith(".env"):
        raise ValueError(f"Refusing to package secret file: '{path.name}'.")
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError(f"Refusing to package key/certificate file: '{path.name}'.")


def _installed_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def compute_engine_version(repo_root: Path, hrtf_path: Path) -> EngineManifest:
    """Compute deterministic ``engine_version`` SHA-256[:12] over engine code, config, HRTF & pins."""
    root = Path(repo_root).resolve()
    digest = hashlib.sha256()

    auralix_dir = root / "auralix"
    py_files = sorted(
        p for p in auralix_dir.rglob("*.py") if "__pycache__" not in p.parts
    )
    for py_file in py_files:
        assert_safe_to_package(py_file)
        rel = py_file.relative_to(root).as_posix().encode("utf-8")
        digest.update(rel)
        digest.update(b"\x00")
        digest.update(py_file.read_bytes())
        digest.update(b"\x00")

    cfg_file = root / "config.yaml"
    if cfg_file.is_file():
        assert_safe_to_package(cfg_file)
        digest.update(b"config.yaml\x00")
        digest.update(cfg_file.read_bytes())
        digest.update(b"\x00")

    hrtf_sha = sha256_file(hrtf_path) if hrtf_path.is_file() else "missing"
    digest.update(f"hrtf:{hrtf_path.name}:{hrtf_sha}\x00".encode("utf-8"))

    pins = {pkg: _installed_version(pkg) for pkg in OUTPUT_AFFECTING_PACKAGES}
    digest.update(json.dumps(pins, sort_keys=True).encode("utf-8"))

    return EngineManifest(
        engine_version=digest.hexdigest()[:12],
        hrtf_filename=hrtf_path.name,
        hrtf_sha256=hrtf_sha,
        pinned_packages=pins,
        code_file_count=len(py_files),
    )


def compute_split_job_key(
    *,
    audio_sha256: str,
    preview: bool,
    model_name: str,
    segment_seconds: int,
    overlap: float = 0.1,
    shifts: int = 0,
    residual_groups: int = 3,
    engine_version: str,
) -> str:
    """Deterministic deduplication key for a cloud stem-separation job."""
    payload = {
        "kind": "separate",
        "audio_sha256": audio_sha256,
        "preview": bool(preview),
        "model_name": model_name,
        "segment_seconds": int(segment_seconds),
        "overlap": round(float(overlap), 6),
        "shifts": int(shifts),
        "residual_groups": int(residual_groups),
        "engine_version": engine_version,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _copy_safe(src: Path, dst: Path) -> None:
    assert_safe_to_package(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def stage_engine_dataset(
    dest_dir: Path,
    repo_root: Path,
    hrtf_path: Path,
    manifest: EngineManifest,
    dataset_slug: str,
) -> Path:
    """Stage the private versioned engine dataset (code + config + HRTF + Kaggle pins)."""
    out = Path(dest_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(repo_root).resolve()
    auralix_dir = root / "auralix"
    for py_file in sorted(auralix_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(root)
        _copy_safe(py_file, out / rel)

    cfg_file = root / "config.yaml"
    if cfg_file.is_file():
        _copy_safe(cfg_file, out / "config.yaml")

    if hrtf_path.is_file():
        _copy_safe(hrtf_path, out / "hrtf" / hrtf_path.name)

    (out / "engine_manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
    )

    # Pin only output-affecting packages; DO NOT force local torch/torchaudio on Kaggle.
    req_lines = [
        f"{pkg}=={ver}"
        for pkg, ver in manifest.pinned_packages.items()
        if ver != "not-installed" and pkg not in ("PyYAML",)
    ]
    (out / "requirements-kaggle.txt").write_text("\n".join(req_lines) + "\n", encoding="utf-8")

    metadata = {
        "title": f"Auralix Engine {manifest.engine_version}",
        "id": dataset_slug,
        "licenses": [{"name": "MIT"}],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def stage_job_dataset(
    dest_dir: Path,
    *,
    audio_path: Path,
    job_spec: dict[str, Any],
    dataset_slug: str,
    job_key: str,
) -> Path:
    """Stage a private per-job input dataset (song audio + ``job.json``)."""
    out = Path(dest_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    audio_ext = audio_path.suffix.lower() or ".wav"
    _copy_safe(audio_path, out / f"input{audio_ext}")

    spec = dict(job_spec)
    spec["input_filename"] = f"input{audio_ext}"
    spec["job_key"] = job_key
    (out / "job.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    metadata = {
        "title": f"Auralix Job {job_key}",
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def verify_result_manifest(
    output_dir: Path,
    *,
    expected_engine_version: str,
    expected_job_key: str,
) -> dict[str, Any]:
    """Verify downloaded Kaggle outputs against ``result_manifest.json`` checksums and version."""
    manifest_path = Path(output_dir) / "result_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Downloaded cloud output is missing result_manifest.json.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    got_engine = str(manifest.get("engine_version", ""))
    if got_engine != expected_engine_version:
        raise ValueError(
            f"Engine version mismatch: expected '{expected_engine_version}', got '{got_engine}'."
        )
    got_key = str(manifest.get("job_key", ""))
    if got_key != expected_job_key:
        raise ValueError(f"Job key mismatch: expected '{expected_job_key}', got '{got_key}'.")

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("result_manifest.json contains no output file entries.")

    for rel_name, info in files.items():
        # Guard against unsafe path traversal in remote manifest
        target = (Path(output_dir) / rel_name).resolve()
        if Path(output_dir).resolve() not in target.parents:
            raise ValueError(f"Unsafe output path in manifest: '{rel_name}'.")
        if not target.is_file():
            raise ValueError(f"Expected cloud output file is missing: '{rel_name}'.")
        expected_size = int(info.get("size_bytes", -1))
        actual_size = target.stat().st_size
        if expected_size >= 0 and actual_size != expected_size:
            raise ValueError(
                f"Size mismatch for '{rel_name}': expected {expected_size} B, got {actual_size} B."
            )
        expected_sha = str(info.get("sha256", "")).lower()
        actual_sha = sha256_file(target).lower()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch for '{rel_name}' (download may be corrupted)."
            )

    return manifest
