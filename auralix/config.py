"""Typed configuration loader for Auralix.

Resolves all data paths relative to the repository root so no absolute paths
are hard-coded anywhere in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` (or this file) until ``config.yaml`` is found."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        if (directory / "config.yaml").is_file():
            return directory
    # Fallback to the parent of the auralix package
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PathsConfig:
    hrtf_dir: Path
    cache_dir: Path
    projects_dir: Path
    samples_dir: Path
    eval_dir: Path


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 44100
    block_size: int = 2048
    target_peak: float = 0.98
    true_peak_limit_dbtp: float = -1.0
    loudness_mode: str = "match"
    headroom_lufs: float = -18.0
    min_distance_m: float = 0.25
    reference_distance_m: float = 1.0
    lf_crossover_hz: float = 150.0
    spatial_amount_default: float = 0.7
    air_absorption_enabled: bool = True
    air_absorption_start_m: float = 4.0
    air_absorption_cutoff_near_hz: float = 20000.0
    air_absorption_cutoff_far_hz: float = 7500.0
    air_absorption_max_distance_m: float = 18.0


@dataclass(frozen=True)
class HrtfConfig:
    default_file: str = "mit_kemar_normal_pinna.sofa"
    interpolation: str = "idw"
    idw_neighbors: int = 4
    diffuse_field_eq: bool = True
    high_shelf_db: float = 2.0


@dataclass(frozen=True)
class AiConfig:
    model_name: str = "htdemucs_6s"
    segment_seconds: int = 5
    fp16: bool = True
    shifts: int = 0
    overlap: float = 0.1
    preview_seconds: int = 30
    device: str = "auto"
    residual_groups: int = 3
    silence_rms_threshold: float = 0.004
    silence_rel_threshold: float = 0.015
    tagger_enabled: bool = True
    tagger_confidence_threshold: float = 0.25


@dataclass(frozen=True)
class ApiConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass(frozen=True)
class CloudConfig:
    enabled: bool = False
    auto_fallback_local: bool = True
    machine_shape: str = "NvidiaTeslaT4"
    poll_interval_seconds: float = 10.0
    dataset_ready_timeout_seconds: float = 180.0
    queue_timeout_seconds: float = 300.0
    processing_timeout_seconds: float = 900.0
    staging_dir: Path = field(default_factory=lambda: Path("data/cloud_jobs"))


@dataclass(frozen=True)
class AuralixConfig:
    repo_root: Path
    paths: PathsConfig
    audio: AudioConfig = field(default_factory=AudioConfig)
    hrtf: HrtfConfig = field(default_factory=HrtfConfig)
    ai: AiConfig = field(default_factory=AiConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)

    @property
    def default_hrtf_path(self) -> Path:
        return self.paths.hrtf_dir / self.hrtf.default_file


def _resolve(root: Path, raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (root / path).resolve()


def load_config(config_path: Path | None = None) -> AuralixConfig:
    """Load and validate ``config.yaml`` from disk."""
    root = find_repo_root(config_path)
    cfg_file = config_path or (root / "config.yaml")
    data: dict[str, Any] = {}
    if cfg_file.is_file():
        with cfg_file.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}

    raw_paths = data.get("paths", {})
    paths = PathsConfig(
        hrtf_dir=_resolve(root, raw_paths.get("hrtf_dir", "data/hrtf")),
        cache_dir=_resolve(root, raw_paths.get("cache_dir", "data/cache")),
        projects_dir=_resolve(root, raw_paths.get("projects_dir", "data/projects")),
        samples_dir=_resolve(root, raw_paths.get("samples_dir", "data/samples")),
        eval_dir=_resolve(root, raw_paths.get("eval_dir", "data/eval")),
    )

    audio = AudioConfig(**data.get("audio", {}))
    hrtf = HrtfConfig(**data.get("hrtf", {}))
    ai = AiConfig(**data.get("ai", {}))
    api = ApiConfig(**data.get("api", {}))
    raw_cloud = dict(data.get("cloud", {}))
    raw_staging = raw_cloud.pop("staging_dir", "data/cloud_jobs")
    cloud = CloudConfig(staging_dir=_resolve(root, raw_staging), **raw_cloud)
    return AuralixConfig(
        repo_root=root,
        paths=paths,
        audio=audio,
        hrtf=hrtf,
        ai=ai,
        api=api,
        cloud=cloud,
    )
