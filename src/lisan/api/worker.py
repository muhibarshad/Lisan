"""Background job worker.

A bounded :class:`ThreadPoolExecutor` in the API process. Deliberately not
Celery or an external queue: the brief rules out unnecessary infrastructure,
and the actual work (Whisper, then an LLM) is CPU-bound and serialised by the
hardware anyway. Running two jobs at once on a 4-core laptop makes both slower,
so the default concurrency is 1.

Progress is written to the job store; the SSE endpoint reads it from there.
Coupling the worker directly to HTTP connections would mean a client
disconnect could lose progress.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from lisan.config.settings import Settings
from lisan.errors import LisanError
from lisan.pipeline.events import ProgressEvent
from lisan.store.jobs import JobStore

logger = logging.getLogger(__name__)


class JobWorker:
    """Runs pipeline jobs off the request thread."""

    def __init__(self, store: JobStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._pool = ThreadPoolExecutor(
            max_workers=settings.api.max_concurrent_jobs,
            thread_name_prefix="lisan-job",
        )
        self._futures: dict[str, Future] = {}

    def submit(self, job_id: str, source: str, source_kind: str) -> None:
        future = self._pool.submit(self._run, job_id, source, source_kind)
        self._futures[job_id] = future
        future.add_done_callback(lambda _f: self._futures.pop(job_id, None))

    def is_running(self, job_id: str) -> bool:
        future = self._futures.get(job_id)
        return future is not None and future.running()

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=not wait)

    # -- execution --------------------------------------------------------

    def _run(self, job_id: str, source: str, source_kind: str) -> None:
        from lisan.pipeline.pipeline import Pipeline

        self.store.mark_running(job_id)

        def on_progress(event: ProgressEvent) -> None:
            self.store.mark_progress(
                job_id, event.stage.value, event.progress, event.message
            )

        try:
            job = self.store.get(job_id)
            settings = self._job_settings(job)
            pipeline = Pipeline(settings=settings, progress=on_progress)
            workspace = self.store.workspace(job_id)

            if source_kind == "text":
                document = pipeline.run_from_transcript(
                    source,
                    language=job.language if job.language != "auto" else None,
                    title=job.title or "Text",
                )
            else:
                document = pipeline.run(source, workdir=workspace)

            self.store.mark_complete(job_id, document)
            logger.info("Job %s complete: %d lines", job_id, document.line_count)

            if self.settings.storage.cleanup_media:
                self._cleanup_media(workspace)

        except LisanError as exc:
            logger.warning("Job %s failed: %s", job_id, exc.message)
            self.store.mark_failed(
                job_id, exc.message, code=exc.code, remedy=exc.remedy
            )
        except Exception:
            logger.exception("Job %s crashed", job_id)
            self.store.mark_failed(
                job_id,
                "An unexpected error occurred while processing this job.",
                code="internal_error",
                remedy=(
                    "This is likely a bug. Please report it with the details "
                    "from the server log."
                ),
            )

    def _job_settings(self, job) -> Settings:
        """Clone global settings with the job's own language choices."""
        settings = self.settings.model_copy(deep=True)
        if job.language and job.language != "auto":
            settings.pipeline.language = job.language
            settings.transcription.language = job.language
        if job.target_language:
            settings.pipeline.target_language = job.target_language
            settings.translation.target_language = job.target_language
        return settings

    def _cleanup_media(self, workspace: Path) -> None:
        """Delete intermediate audio/video, keeping the document.

        Media files dominate disk usage and are not needed once analysis is
        done, but the document must survive.
        """
        for pattern in ("source.*", "audio.*"):
            for path in workspace.glob(pattern):
                try:
                    path.unlink()
                except OSError:
                    pass


__all__ = ["JobWorker"]
