"""Optional Kaggle Cloud Mode for Auralix (batch GPU stem splitting & export)."""

from auralix.cloud.kaggle_client import (
    CloudClient,
    CloudError,
    KaggleAuthStatus,
    OfficialKaggleClient,
    detect_kaggle_auth,
)
from auralix.cloud.manager import CloudJobManager
from auralix.cloud.packaging import (
    EngineManifest,
    compute_engine_version,
    compute_split_job_key,
    verify_result_manifest,
)

__all__ = [
    "CloudClient",
    "CloudError",
    "CloudJobManager",
    "EngineManifest",
    "KaggleAuthStatus",
    "OfficialKaggleClient",
    "compute_engine_version",
    "compute_split_job_key",
    "detect_kaggle_auth",
    "verify_result_manifest",
]
