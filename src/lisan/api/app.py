"""FastAPI application.

Endpoints:

    POST   /api/jobs              submit a URL or text
    POST   /api/jobs/upload       submit a file
    GET    /api/jobs              list jobs
    GET    /api/jobs/{id}         job status
    GET    /api/jobs/{id}/events  live progress (SSE)
    GET    /api/jobs/{id}/document   the analysed document as JSON
    GET    /api/jobs/{id}/export  download in any supported format
    DELETE /api/jobs/{id}         delete a job and its files
    GET    /api/system            capabilities and provider health

Progress uses Server-Sent Events rather than WebSockets: the stream is one
directional and SSE reconnects automatically, so it is both simpler and more
robust here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from lisan.api.worker import JobWorker
from lisan.config.settings import Settings, get_settings
from lisan.errors import LisanError
from lisan.render.registry import FORMATS, get_renderer
from lisan.store.jobs import JobStatus, JobStore

logger = logging.getLogger(__name__)

#: How often the SSE stream polls the job store, in seconds. Fast enough to
#: feel live, slow enough not to hammer SQLite.
POLL_INTERVAL = 0.4

#: Override with ``LISAN_WEB_DIR`` when the UI is built somewhere other than
#: ``apps/web/out`` relative to the repo root.
_WEB_DIR_ENV = "LISAN_WEB_DIR"


# --------------------------------------------------------------------------
# Request/response models
# --------------------------------------------------------------------------


class CreateJobRequest(BaseModel):
    """Submit a URL or a block of text."""

    url: str | None = Field(default=None, description="Media URL to download.")
    text: str | None = Field(
        default=None, description="Text to analyze, skipping transcription."
    )
    language: str = Field(default="auto", description="Source language, or 'auto'.")
    target_language: str = Field(
        default="en", description="Language for the explanations."
    )

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        parsed = urlparse(v)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Provide a full http:// or https:// URL.")
        return v


class JobResponse(BaseModel):
    """Mirrors :meth:`lisan.store.jobs.Job.to_dict` so create/get match list/SSE."""

    id: str
    status: str
    source: str
    source_kind: str
    title: str | None = None
    language: str | None = None
    target_language: str = "en"
    stage: str
    progress: float
    percent: int
    message: str | None = None
    line_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: dict[str, Any] | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application.

    A factory rather than a module-level singleton so tests can construct an
    isolated instance with their own settings and temp directories.
    """
    config = settings or get_settings()
    config.ensure_dirs()

    store = JobStore(config)
    worker = JobWorker(store, config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("Lisan API starting (data: %s)", config.storage.data_dir)
        yield
        worker.shutdown(wait=False)

    app = FastAPI(
        title="Lisan API",
        description=(
            "Turn spoken audio into a structured language-learning document. "
            "Runs locally; nothing is uploaded to third parties unless you "
            "configure a remote provider."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    app.state.settings = config
    app.state.store = store
    app.state.worker = worker

    _register_error_handlers(app)
    _register_routes(app)
    _mount_web_ui(app)
    return app


def _resolve_web_out() -> Path | None:
    """Locate the Next.js static export directory, if one has been built."""
    env = os.environ.get(_WEB_DIR_ENV)
    if env:
        candidate = Path(env).expanduser().resolve()
        if (candidate / "index.html").is_file():
            return candidate
        logger.warning("LISAN_WEB_DIR=%s has no index.html; UI not mounted", env)
        return None

    # src/lisan/api/app.py -> repo root is parents[3] when running from a
    # source checkout (…/src/lisan/api/app.py).
    here = Path(__file__).resolve()
    for root in (here.parents[3], here.parents[2], Path.cwd()):
        candidate = root / "apps" / "web" / "out"
        if (candidate / "index.html").is_file():
            return candidate
    return None


def _mount_web_ui(app: FastAPI) -> None:
    """Serve the static Next export and SPA-fallback for `/jobs/<id>/`.

    Registered after API routes so `/api/*` always wins. Missing UI assets
    are silent: `lisan serve` still works as an API-only backend when the
    frontend has not been built.
    """
    web_root = _resolve_web_out()
    if web_root is None:
        logger.info("No apps/web/out found; serving API only")
        return

    logger.info("Serving web UI from %s", web_root)

    @app.get("/", include_in_schema=False)
    async def web_index() -> FileResponse:
        return FileResponse(web_root / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def web_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not found")

        # Exact file (JS/CSS/favicon, or a pre-rendered HTML page).
        direct = web_root / full_path
        if direct.is_file():
            return FileResponse(direct)

        # Next trailingSlash export: /library/ -> library/index.html
        as_index = web_root / full_path / "index.html"
        if as_index.is_file():
            return FileResponse(as_index)

        # /library -> library.html or library/index.html
        html = web_root / f"{full_path}.html"
        if html.is_file():
            return FileResponse(html)

        # Job detail URLs are not pre-rendered; serve the /jobs/ shell.
        if full_path == "jobs" or full_path.startswith("jobs/"):
            for shell in (
                web_root / "jobs" / "index.html",
                web_root / "jobs.html",
            ):
                if shell.is_file():
                    return FileResponse(shell)

        # Unknown client routes fall back to the home shell rather than a
        # bare 404, matching the local-first SPA expectation.
        return FileResponse(web_root / "index.html")


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(LisanError)
    async def handle_lisan_error(_request: Request, exc: LisanError) -> JSONResponse:
        """Return the structured error, never a traceback."""
        return JSONResponse(status_code=exc.http_status, content={"error": exc.to_dict()})

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred.",
                    "remedy": "Please report this with the server log.",
                }
            },
        )


def _get_store(request: Request) -> JobStore:
    return request.app.state.store


def _get_worker(request: Request) -> JobWorker:
    return request.app.state.worker


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _register_routes(app: FastAPI) -> None:
    # -- health and capabilities ------------------------------------------

    @app.get("/api/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/system", tags=["system"])
    async def system(
        settings: Settings = Depends(_get_settings),
    ) -> dict[str, Any]:
        """Report configuration and provider health.

        The UI uses this to warn about a missing LLM *before* the user waits
        through a transcription only to find explanations were skipped.
        """
        from lisan.languages.base import supported_languages
        from lisan.providers import registry

        def probe(kind: str, name: str, **kwargs: Any) -> dict[str, Any]:
            try:
                provider = registry.create(kind, name, **kwargs)
                ok, reason = provider.is_available()
            except Exception as exc:
                ok, reason = False, str(exc)
            return {"provider": name, "available": ok, "detail": reason}

        return {
            "version": "0.1.0",
            "formats": list(FORMATS),
            "languages": supported_languages(),
            "config": {
                "transcription_model": settings.transcription.model,
                "llm_model": settings.llm.model,
                "device": settings.device.value,
                "target_language": settings.pipeline.target_language,
                "max_upload_mb": settings.storage.max_upload_mb,
                "offline": settings.offline,
            },
            "providers": {
                "transcription": probe(
                    "transcription",
                    settings.transcription.provider,
                    model=settings.transcription.model,
                ),
                "morphology": probe(
                    "morphology", settings.linguistics.morphology_provider
                ),
                "llm": probe(
                    "llm",
                    settings.llm.provider,
                    model=settings.llm.model,
                    base_url=settings.llm.base_url,
                ),
                "download": probe("media", "url"),
            },
        }

    # -- job creation -----------------------------------------------------

    @app.post("/api/jobs", response_model=JobResponse, status_code=202, tags=["jobs"])
    async def create_job(
        payload: CreateJobRequest,
        store: JobStore = Depends(_get_store),
        worker: JobWorker = Depends(_get_worker),
        settings: Settings = Depends(_get_settings),
    ) -> JobResponse:
        """Queue a URL or a block of text for processing."""
        if not payload.url and not payload.text:
            raise HTTPException(
                status_code=422, detail="Provide either 'url' or 'text'."
            )
        if payload.url and payload.text:
            raise HTTPException(
                status_code=422, detail="Provide only one of 'url' or 'text'."
            )
        if payload.url and settings.offline:
            raise HTTPException(
                status_code=403,
                detail="Offline mode is enabled, so URLs cannot be downloaded.",
            )

        job_id = uuid.uuid4().hex[:12]
        source = payload.url or (payload.text or "")
        kind = "url" if payload.url else "text"

        store.create(
            job_id,
            source=source if kind == "url" else "(text input)",
            source_kind=kind,
            language=payload.language,
            target_language=payload.target_language,
        )
        worker.submit(job_id, source, kind)
        return JobResponse(**store.get(job_id).to_dict())

    @app.post(
        "/api/jobs/upload",
        response_model=JobResponse,
        status_code=202,
        tags=["jobs"],
    )
    async def upload_job(
        file: UploadFile = File(..., description="Audio or video file."),
        language: str = Form("auto"),
        target_language: str = Form("en"),
        store: JobStore = Depends(_get_store),
        worker: JobWorker = Depends(_get_worker),
        settings: Settings = Depends(_get_settings),
    ) -> JobResponse:
        """Upload a local file for processing.

        The file is streamed to the job workspace in chunks so a large video
        never has to fit in memory.
        """
        job_id = uuid.uuid4().hex[:12]
        workspace = store.workspace(job_id)
        safe_name = _safe_filename(file.filename or "upload")
        destination = workspace / safe_name

        limit = settings.storage.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with destination.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > limit:
                        handle.close()
                        destination.unlink(missing_ok=True)
                        store.delete(job_id)
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"File exceeds the {settings.storage.max_upload_mb} MB "
                                "limit. Raise LISAN_STORAGE__MAX_UPLOAD_MB to allow more."
                            ),
                        )
                    handle.write(chunk)
        finally:
            await file.close()

        if written == 0:
            destination.unlink(missing_ok=True)
            store.delete(job_id)
            raise HTTPException(status_code=422, detail="The uploaded file is empty.")

        store.create(
            job_id,
            source=safe_name,
            source_kind="file",
            language=language,
            target_language=target_language,
        )
        worker.submit(job_id, str(destination), "file")
        return JobResponse(**store.get(job_id).to_dict())

    # -- job inspection ---------------------------------------------------

    @app.get("/api/jobs", tags=["jobs"])
    async def list_jobs(
        limit: int = 50,
        offset: int = 0,
        store: JobStore = Depends(_get_store),
    ) -> dict[str, Any]:
        jobs = store.list(limit=min(limit, 200), offset=offset)
        return {"jobs": [job.to_dict() for job in jobs]}

    @app.get("/api/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    async def get_job(
        job_id: str, store: JobStore = Depends(_get_store)
    ) -> JobResponse:
        return JobResponse(**store.get(job_id).to_dict())

    @app.get("/api/jobs/{job_id}/events", tags=["jobs"])
    async def job_events(
        job_id: str,
        request: Request,
        store: JobStore = Depends(_get_store),
    ) -> EventSourceResponse:
        """Stream progress until the job reaches a terminal state.

        Only actual changes are emitted, so an idle stage does not spam the
        client. The generator exits when the job finishes or the client
        disconnects.
        """
        store.get(job_id)  # 404 now rather than inside the stream

        async def publish() -> AsyncIterator[dict[str, str]]:
            import json

            last_signature: tuple | None = None
            while True:
                if await request.is_disconnected():
                    return

                job = store.find(job_id)
                if job is None:
                    yield {
                        "event": "error",
                        "data": json.dumps({"message": "Job disappeared."}),
                    }
                    return

                signature = (job.status, job.stage, round(job.progress, 3), job.message)
                if signature != last_signature:
                    last_signature = signature
                    yield {"event": "progress", "data": json.dumps(job.to_dict())}

                if JobStatus(job.status).is_terminal:
                    yield {
                        "event": "done",
                        "data": json.dumps(job.to_dict()),
                    }
                    return

                await asyncio.sleep(POLL_INTERVAL)

        return EventSourceResponse(publish())

    @app.get("/api/jobs/{job_id}/document", tags=["jobs"])
    async def get_document(
        job_id: str, store: JobStore = Depends(_get_store)
    ) -> Response:
        document = store.load_document(job_id)
        return Response(
            content=document.model_dump_json(exclude_none=True),
            media_type="application/json",
        )

    @app.get("/api/jobs/{job_id}/export", tags=["jobs"])
    async def export_document(
        job_id: str,
        fmt: Literal["markdown", "json", "html", "srt", "vtt", "anki"] = "markdown",
        download: bool = False,
        store: JobStore = Depends(_get_store),
    ) -> Response:
        """Render the document in the requested format."""
        document = store.load_document(job_id)
        renderer = get_renderer(fmt)
        body = renderer.render(document)

        headers = {}
        if download:
            stem = _safe_filename(document.title or "lisan") or "lisan"
            headers["Content-Disposition"] = (
                f'attachment; filename="{stem}.{renderer.extension}"'
            )

        return PlainTextResponse(
            content=body, media_type=renderer.media_type, headers=headers
        )

    @app.delete("/api/jobs/{job_id}", status_code=204, tags=["jobs"])
    async def delete_job(
        job_id: str, store: JobStore = Depends(_get_store)
    ) -> Response:
        store.get(job_id)
        store.delete(job_id)
        return Response(status_code=204)


def _safe_filename(name: str) -> str:
    """Reduce an uploaded filename to a bare, inert basename.

    Prevents an upload named ``../../etc/passwd`` from escaping the workspace.

    Backslashes are converted to slashes first: a client may be on Windows
    while the server is not, and ``PurePosixPath`` does not treat ``\\`` as a
    separator -- so ``..\\..\\x`` would otherwise arrive here intact.
    """
    import re
    from pathlib import PurePosixPath

    base = PurePosixPath(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^\w\s.\-]", "", base, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    # Leading dots would produce '..' or a hidden file; neither is wanted.
    cleaned = cleaned.lstrip(".")
    return cleaned[:120] or "upload"


#: Module-level app for ``uvicorn lisan.api.app:app``.
app = create_app()


__all__ = ["app", "create_app"]
