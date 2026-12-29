"""FastAPI application factory for Auralix."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from auralix.api.jobs import ProjectStore
from auralix.api.routes import router
from auralix.api.ws import ConnectionHub
from auralix.cloud import CloudClient, CloudJobManager
from auralix.config import load_config

if TYPE_CHECKING:
    from auralix.ai.labeler import TaggerFn
    from auralix.ai.separator import BackendSeparatorFn


def _resolve_hrtf(default_path: Path, hrtf_dir: Path) -> Path:
    if default_path.is_file():
        return default_path
    if hrtf_dir.is_dir():
        candidates = sorted(hrtf_dir.glob("*.sofa"))
        if candidates:
            return candidates[0]
    return default_path


def create_app(
    *,
    projects_dir: Path | None = None,
    cache_dir: Path | None = None,
    eval_dir: Path | None = None,
    hrtf_path: Path | None = None,
    separator_backend: BackendSeparatorFn | None = None,
    tagger_fn: TaggerFn | None = None,
    cloud_client: CloudClient | None = None,
    cloud_staging_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI app (with optional path/backend overrides for tests)."""
    cfg = load_config()
    eff_projects = Path(projects_dir) if projects_dir is not None else cfg.paths.projects_dir
    eff_cache = Path(cache_dir) if cache_dir is not None else cfg.paths.cache_dir
    eff_eval = Path(eval_dir) if eval_dir is not None else cfg.paths.eval_dir
    eff_hrtf = Path(hrtf_path) if hrtf_path is not None else _resolve_hrtf(cfg.default_hrtf_path, cfg.paths.hrtf_dir)

    app = FastAPI(
        title="Auralix Spatial Audio API",
        version="0.1.0",
        description="Backend API and WebSocket hub for Auralix stereo-to-3D spatial audio.",
    )

    # Allow local Vite dev server and LAN clients (e.g. phone gyroscope page)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config = cfg
    app.state.projects_dir = eff_projects
    app.state.cache_dir = eff_cache
    app.state.eval_dir = eff_eval
    app.state.hrtf_path = eff_hrtf
    app.state.separator_backend = separator_backend
    app.state.tagger_fn = tagger_fn
    eff_cloud_cfg = cfg.cloud
    if cloud_staging_dir is not None:
        from dataclasses import replace
        eff_cloud_cfg = replace(cfg.cloud, staging_dir=Path(cloud_staging_dir))
    app.state.cloud_manager = CloudJobManager(
        repo_root=cfg.repo_root,
        hrtf_path=eff_hrtf,
        config=eff_cloud_cfg,
        client=cloud_client,
    )
    app.state.store = ProjectStore(eff_projects)
    app.state.hub = ConnectionHub()

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors: list[dict[str, Any]] = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []))
            errors.append({"field": loc, "message": err.get("msg", "Invalid value")})
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid request payload.", "details": errors},
        )

    app.include_router(router)
    return app


app = create_app()
