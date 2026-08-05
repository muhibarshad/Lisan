"""Job store.

SQLite plus the filesystem -- no Redis, no message broker, no external
services. The brief asks for scalability without a painful install, and for a
single-user local tool a WAL-mode SQLite database and a thread pool is the
right amount of machinery. Swapping in PostgreSQL later is a URL change,
because all access goes through SQLAlchemy.

Documents are stored as JSON on disk rather than in the database. They are
large, read whole, and never queried by content, so a BLOB column would buy
nothing.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from lisan.config.settings import Settings, get_settings
from lisan.domain.models import LearningDocument
from lisan.errors import JobNotFoundError


def _utcnow() -> datetime:
    return datetime.now(UTC)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED)


class Base(DeclarativeBase):
    pass


class Job(Base):
    """One processing request."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.PENDING.value)
    #: URL or original filename.
    source: Mapped[str] = mapped_column(Text)
    source_kind: Mapped[str] = mapped_column(String(16), default="url")
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    target_language: Mapped[str] = mapped_column(String(16), default="en")

    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)

    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_remedy: Mapped[str | None] = mapped_column(Text, nullable=True)

    #: Path to the rendered JSON document, relative to the data directory.
    document_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    line_count: Mapped[int] = mapped_column(Integer, default=0)
    warnings: Mapped[list[str]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "source": self.source,
            "source_kind": self.source_kind,
            "title": self.title,
            "language": self.language,
            "target_language": self.target_language,
            "stage": self.stage,
            "progress": round(self.progress, 4),
            "percent": int(round(self.progress * 100)),
            "message": self.message,
            "line_count": self.line_count,
            "warnings": self.warnings or [],
            "error": (
                {
                    "code": self.error_code,
                    "message": self.error_message,
                    "remedy": self.error_remedy,
                }
                if self.error_message
                else None
            ),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }


class JobStore:
    """Thread-safe job persistence."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()

        url = self.settings.storage.resolved_database_url()
        # check_same_thread=False: the worker pool and the request handlers
        # share this engine. SQLAlchemy's pool serialises access.
        connect_args = (
            {"check_same_thread": False} if url.startswith("sqlite") else {}
        )
        self.engine = create_engine(url, connect_args=connect_args, future=True)

        if url.startswith("sqlite"):
            # WAL lets a reader (an SSE stream polling status) proceed while
            # the worker writes progress. Without it they block each other.
            @event.listens_for(self.engine, "connect")
            def _set_pragmas(dbapi_connection, _record):  # type: ignore[no-untyped-def]
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=5000")
                cursor.close()

        Base.metadata.create_all(self.engine)
        self._sessions = sessionmaker(bind=self.engine, expire_on_commit=False)
        self._lock = threading.Lock()

    def session(self) -> Session:
        return self._sessions()

    # -- lifecycle --------------------------------------------------------

    def create(
        self,
        job_id: str,
        source: str,
        source_kind: str = "url",
        language: str | None = None,
        target_language: str = "en",
    ) -> Job:
        with self._lock, self.session() as session:
            job = Job(
                id=job_id,
                source=source,
                source_kind=source_kind,
                language=language,
                target_language=target_language,
                status=JobStatus.PENDING.value,
                warnings=[],
            )
            session.add(job)
            session.commit()
            return job

    def get(self, job_id: str) -> Job:
        with self.session() as session:
            job = session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(
                    f"No job with id '{job_id}'.",
                    remedy="It may have been deleted, or the id may be wrong.",
                )
            return job

    def find(self, job_id: str) -> Job | None:
        with self.session() as session:
            return session.get(Job, job_id)

    def list(self, limit: int = 50, offset: int = 0) -> list[Job]:
        with self.session() as session:
            stmt = (
                select(Job)
                .order_by(Job.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            return list(session.scalars(stmt))

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock, self.session() as session:
            job = session.get(Job, job_id)
            if job is None:
                return
            for key, value in fields.items():
                setattr(job, key, value)
            session.commit()

    def mark_running(self, job_id: str) -> None:
        self.update(
            job_id,
            status=JobStatus.RUNNING.value,
            started_at=_utcnow(),
            stage="fetching",
        )

    def mark_progress(
        self, job_id: str, stage: str, progress: float, message: str
    ) -> None:
        self.update(job_id, stage=stage, progress=progress, message=message)

    def mark_complete(self, job_id: str, document: LearningDocument) -> Path:
        """Persist the finished document and mark the job done."""
        path = self._document_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            document.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
        )

        self.update(
            job_id,
            status=JobStatus.COMPLETE.value,
            stage="complete",
            progress=1.0,
            message="Complete",
            finished_at=_utcnow(),
            title=document.title,
            language=document.language.code,
            line_count=document.line_count,
            warnings=list(document.warnings),
            document_path=str(path.relative_to(self.settings.storage.data_dir)),
        )
        return path

    def mark_failed(
        self,
        job_id: str,
        message: str,
        code: str = "error",
        remedy: str | None = None,
    ) -> None:
        self.update(
            job_id,
            status=JobStatus.FAILED.value,
            stage="failed",
            message=message,
            error_code=code,
            error_message=message,
            error_remedy=remedy,
            finished_at=_utcnow(),
        )

    # -- documents --------------------------------------------------------

    def _document_path(self, job_id: str) -> Path:
        return self.settings.storage.jobs_dir / job_id / "document.json"

    def load_document(self, job_id: str) -> LearningDocument:
        job = self.get(job_id)
        if not job.document_path:
            raise JobNotFoundError(
                "This job has no document yet.",
                remedy=f"Its status is '{job.status}'. Wait for it to complete.",
            )
        path = self.settings.storage.data_dir / job.document_path
        if not path.exists():
            raise JobNotFoundError(
                "The document file is missing.",
                remedy="It may have been deleted from disk. Re-run the job.",
            )
        return LearningDocument.model_validate(json.loads(path.read_text("utf-8")))

    def workspace(self, job_id: str) -> Path:
        path = self.settings.storage.jobs_dir / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def delete(self, job_id: str) -> None:
        import shutil

        with self._lock, self.session() as session:
            job = session.get(Job, job_id)
            if job is not None:
                session.delete(job)
                session.commit()
        shutil.rmtree(
            self.settings.storage.jobs_dir / job_id, ignore_errors=True
        )


__all__ = ["Job", "JobStatus", "JobStore"]
