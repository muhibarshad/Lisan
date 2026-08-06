"""Configuration.

All tunables live here. No module elsewhere reads ``os.environ`` directly and
no model name or filesystem path is hard-coded in business logic.

Settings load from, in increasing order of precedence:

1. defaults defined below
2. a ``.env`` file in the working directory
3. environment variables prefixed ``LISAN_``

Nested values use a double underscore::

    LISAN_TRANSCRIPTION__MODEL=medium
    LISAN_LLM__PROVIDER=llamacpp
    LISAN_LLM__BASE_URL=http://127.0.0.1:8080
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Device(str, Enum):
    """Compute device. ``AUTO`` probes for CUDA and falls back to CPU."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class ComputeType(str, Enum):
    """CTranslate2 quantisation. ``int8`` is the CPU sweet spot."""

    AUTO = "auto"
    INT8 = "int8"
    INT8_FLOAT16 = "int8_float16"
    FLOAT16 = "float16"
    FLOAT32 = "float32"


def _default_data_dir() -> Path:
    """XDG-compliant data directory, overridable via ``LISAN_DATA_DIR``."""
    if env := os.environ.get("LISAN_DATA_DIR"):
        return Path(env).expanduser()
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "share"
    return root / "lisan"


class TranscriptionSettings(BaseSettings):
    """Speech-to-text configuration."""

    model_config = SettingsConfigDict(env_prefix="LISAN_TRANSCRIPTION__", extra="ignore")

    #: Registered provider name. See ``lisan.providers.registry``.
    provider: str = "faster-whisper"
    #: Whisper size: tiny | base | small | medium | large-v3 | distil-large-v3.
    #: 'small' balances Arabic quality against CPU time; see docs/models.md.
    model: str = "small"
    device: Device = Device.AUTO
    compute_type: ComputeType = ComputeType.AUTO
    #: 0 lets CTranslate2 choose based on core count.
    cpu_threads: int = 0
    #: Beam size >1 improves accuracy at roughly linear cost.
    beam_size: int = 5
    #: Word-level timestamps. Required for click-a-word playback.
    word_timestamps: bool = True
    #: Voice-activity detection trims silence and reduces hallucinated text.
    vad_filter: bool = True
    #: None means auto-detect.
    language: str | None = None
    #: Optional bias prompt; helps with proper nouns and Quranic register.
    initial_prompt: str | None = None
    #: Where CTranslate2/HF caches model weights.
    download_root: Path | None = None
    #: ``openai-whisper`` backend only. Python interpreter that has the
    #: stock ``whisper`` package + torch installed. When unset the provider
    #: auto-detects it from the shebang of the ``whisper`` binary on PATH.
    openai_python: str | None = None

    @field_validator("cpu_threads")
    @classmethod
    def _sane_threads(cls, v: int) -> int:
        if v < 0:
            raise ValueError("cpu_threads must be >= 0 (0 = auto)")
        return v


class LLMSettings(BaseSettings):
    """Local instruction-model configuration."""

    model_config = SettingsConfigDict(env_prefix="LISAN_LLM__", extra="ignore")

    #: ollama | llamacpp | openai-compatible | null
    provider: str = "ollama"
    #: Apache-2.0, ~2.5 GB at Q4_K_M, 119 languages, no <think> blocks.
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    base_url: str = "http://127.0.0.1:11434"
    #: Only used by openai-compatible endpoints. Never required locally.
    api_key: str | None = None
    #: Low temperature: this is analysis, not creative writing.
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=2048, gt=0)
    #: Per-request timeout. Generous on purpose: a 4B model generating a few
    #: hundred constrained tokens on a laptop CPU runs at roughly 2-3 tokens
    #: per second, so a passage summary can take minutes. A timeout that is
    #: too tight turns "slow" into "failed" and loses work already done.
    timeout: float = Field(default=300.0, gt=0)
    #: Retries on transport errors or schema-validation failure.
    max_retries: int = Field(default=2, ge=0)
    #: Lines analyzed concurrently. Raising this past core count hurts on CPU.
    concurrency: int = Field(default=2, ge=1, le=32)
    #: Ask the server to constrain output to a JSON schema when supported.
    structured_output: bool = True
    #: Context window hint passed to the runtime.
    context_length: int = Field(default=8192, gt=0)


class TranslationSettings(BaseSettings):
    """Sentence-translation configuration.

    ``llm`` reuses the instruction model. Dedicated NMT (Opus-MT, MADLAD-400)
    is optional and both are Apache-2.0. NLLB-200 is intentionally *not*
    offered as a default because it is CC-BY-NC, which is incompatible with
    this project's permissive licensing.
    """

    model_config = SettingsConfigDict(env_prefix="LISAN_TRANSLATION__", extra="ignore")

    #: llm | opus-mt | madlad | null
    provider: str = "llm"
    model: str | None = None
    device: Device = Device.AUTO
    compute_type: ComputeType = ComputeType.INT8
    target_language: str = "en"


class LinguisticsSettings(BaseSettings):
    """Morphology/transliteration configuration.

    The default Arabic analyzer is Lisan's own rule-based implementation,
    which is dependency-free and permissively licensed. CAMeL Tools is
    supported but opt-in: its CALIMA databases are GPL v2, which would impose
    copyleft obligations on downstream users who may not want them.
    """

    model_config = SettingsConfigDict(env_prefix="LISAN_LINGUISTICS__", extra="ignore")

    #: builtin | camel-tools | null
    morphology_provider: str = "builtin"
    #: For CAMeL Tools only: calima-msa-r13 | calima-egy-r13 | calima-glf-01.
    morphology_database: str | None = None
    #: Romanisation scheme: din31635 | ala-lc-lite | buckwalter | hsb.
    transliteration_scheme: str = "din31635"
    #: Let the LLM gloss words the rule-based analyzer could not resolve.
    llm_gloss_fallback: bool = True


class PipelineSettings(BaseSettings):
    """Stage-level behaviour."""

    model_config = SettingsConfigDict(env_prefix="LISAN_PIPELINE__", extra="ignore")

    #: Explanations are written in this language.
    target_language: str = "en"
    #: Source language; ``auto`` detects.
    language: str = "auto"
    #: Merge/split ASR segments into study-sized lines.
    resegment: bool = True
    #: Upper bound on words per line before splitting.
    max_line_words: int = Field(default=14, gt=0)
    #: Segments shorter than this are merged with the next one.
    min_line_chars: int = Field(default=8, ge=0)
    #: Generate the whole-passage insight section.
    passage_insight: bool = True
    #: Extract the vocabulary list.
    vocabulary: bool = True
    #: Cap on vocabulary entries.
    vocabulary_size: int = Field(default=25, gt=0)
    #: Continue with reduced output when a non-critical stage fails.
    continue_on_stage_error: bool = True


class StorageSettings(BaseSettings):
    """Local persistence. SQLite + filesystem only -- no external services."""

    model_config = SettingsConfigDict(env_prefix="LISAN_STORAGE__", extra="ignore")

    data_dir: Path = Field(default_factory=_default_data_dir)
    #: SQLAlchemy URL. Defaults to SQLite inside ``data_dir``.
    database_url: str | None = None
    #: Delete intermediate media after a job completes.
    cleanup_media: bool = False
    #: Upload ceiling for the web API.
    max_upload_mb: int = Field(default=500, gt=0)

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.data_dir / 'lisan.db'}"


class MediaSettings(BaseSettings):
    """Download and audio-extraction configuration."""

    model_config = SettingsConfigDict(env_prefix="LISAN_MEDIA__", extra="ignore")

    #: Whisper requires 16 kHz mono; changing this will degrade accuracy.
    sample_rate: int = 16_000
    audio_format: str = "wav"
    #: Reject media longer than this. 0 disables the check.
    max_duration_seconds: int = Field(default=3600, ge=0)
    #: yt-dlp format selector; audio-only avoids downloading video streams.
    ytdlp_format: str = "bestaudio/best"
    #: Path to a cookies.txt for sites that require a login. Opt-in only.
    cookies_file: Path | None = None
    download_timeout: float = Field(default=300.0, gt=0)


class APISettings(BaseSettings):
    """HTTP server configuration."""

    model_config = SettingsConfigDict(env_prefix="LISAN_API__", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, lt=65536)
    #: Browser origins allowed to call the API.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    #: Jobs processed simultaneously by the in-process worker.
    max_concurrent_jobs: int = Field(default=1, ge=1)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        # Allow LISAN_API__CORS_ORIGINS="http://a.com,http://b.com"
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v


class Settings(BaseSettings):
    """Root settings object."""

    model_config = SettingsConfigDict(
        env_prefix="LISAN_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    transcription: TranscriptionSettings = Field(default_factory=TranscriptionSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    translation: TranslationSettings = Field(default_factory=TranslationSettings)
    linguistics: LinguisticsSettings = Field(default_factory=LinguisticsSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    media: MediaSettings = Field(default_factory=MediaSettings)
    api: APISettings = Field(default_factory=APISettings)

    #: Global device preference; propagated to sub-settings left on AUTO.
    device: Device = Device.AUTO
    log_level: str = "INFO"
    #: Hard guarantee that nothing leaves the machine. Disables all network
    #: providers, including URL downloads and remote API endpoints.
    offline: bool = False

    @model_validator(mode="after")
    def _propagate_device(self) -> Settings:
        if self.device is not Device.AUTO:
            if self.transcription.device is Device.AUTO:
                self.transcription.device = self.device
            if self.translation.device is Device.AUTO:
                self.translation.device = self.device
        return self

    def ensure_dirs(self) -> None:
        """Create the data directories. Safe to call repeatedly."""
        for path in (
            self.storage.data_dir,
            self.storage.jobs_dir,
            self.storage.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        path = self.storage.jobs_dir / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Drop the cache and re-read the environment. Used by tests and the CLI."""
    get_settings.cache_clear()
    return get_settings()


__all__ = [
    "APISettings",
    "ComputeType",
    "Device",
    "LLMSettings",
    "LinguisticsSettings",
    "MediaSettings",
    "PipelineSettings",
    "Settings",
    "StorageSettings",
    "TranscriptionSettings",
    "TranslationSettings",
    "get_settings",
    "reload_settings",
]
