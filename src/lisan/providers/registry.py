"""Provider registry.

A tiny factory keyed by ``(kind, name)``. Providers register themselves with
the :func:`register` decorator; the pipeline resolves them by the name held in
settings. Construction is lazy so importing Lisan never loads a model.

Third-party plugins are discovered through the ``lisan.providers`` entry-point
group, letting anyone ship a provider in a separate package without patching
this repository.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from lisan.errors import ProviderNotFoundError

logger = logging.getLogger(__name__)

#: Provider categories. Each maps to a protocol in ``lisan.providers.base``.
KINDS = (
    "media",
    "audio",
    "transcription",
    "morphology",
    "transliteration",
    "translation",
    "llm",
)

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {k: {} for k in KINDS}
_ENTRY_POINTS_LOADED = False

F = TypeVar("F", bound=Callable[..., Any])


def register(kind: str, name: str, *, override: bool = False) -> Callable[[F], F]:
    """Register a provider factory.

    :param kind: One of :data:`KINDS`.
    :param name: Registry key used in configuration.
    :param override: Permit replacing an existing registration. Off by default
        so a plugin cannot silently shadow a built-in provider.
    """
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown provider kind '{kind}'. Expected one of: {KINDS}")

    def decorator(factory: F) -> F:
        existing = _REGISTRY[kind].get(name)
        if existing is not None and not override:
            raise ValueError(
                f"A {kind} provider named '{name}' is already registered "
                f"({existing!r}). Pass override=True to replace it."
            )
        _REGISTRY[kind][name] = factory
        logger.debug("Registered %s provider '%s'", kind, name)
        return factory

    return decorator


def _load_entry_points() -> None:
    """Import third-party providers advertised via entry points.

    A broken plugin is logged and skipped rather than breaking the whole
    application.
    """
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True

    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover - Python < 3.8 only
        return

    try:
        eps = entry_points(group="lisan.providers")
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Entry-point discovery failed: %s", exc)
        return

    for ep in eps:
        try:
            ep.load()  # Import triggers the module's @register calls.
            logger.debug("Loaded provider plugin '%s'", ep.name)
        except Exception as exc:
            logger.warning("Could not load provider plugin '%s': %s", ep.name, exc)


def _ensure_builtins() -> None:
    """Import built-in provider modules so their decorators run.

    Imported lazily and defensively: a provider whose optional dependency is
    missing must not prevent the others from registering. Availability is
    reported later by ``is_available()``.
    """
    import importlib

    modules = (
        "lisan.providers.media.local",
        "lisan.providers.media.url",
        "lisan.providers.media.ffmpeg",
        "lisan.providers.transcription.faster_whisper",
        "lisan.providers.transcription.openai_whisper",
        "lisan.providers.transcription.null",
        "lisan.providers.linguistics.arabic_builtin",
        "lisan.providers.linguistics.camel",
        "lisan.providers.linguistics.translit",
        "lisan.providers.llm.ollama",
        "lisan.providers.llm.openai_compat",
        "lisan.providers.llm.llamacpp",
        "lisan.providers.llm.null",
        "lisan.providers.translation.llm_translator",
        "lisan.providers.translation.null",
    )
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Built-in provider module %s unavailable: %s", module, exc)


def available(kind: str) -> list[str]:
    """Names registered for ``kind``."""
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown provider kind '{kind}'")
    _ensure_builtins()
    _load_entry_points()
    return sorted(_REGISTRY[kind])


def create(kind: str, name: str, **kwargs: Any) -> Any:
    """Instantiate a registered provider.

    :raises ProviderNotFoundError: when ``name`` is not registered, listing
        the valid options.
    """
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown provider kind '{kind}'")
    _ensure_builtins()
    _load_entry_points()

    factory = _REGISTRY[kind].get(name)
    if factory is None:
        raise ProviderNotFoundError(kind, name, list(_REGISTRY[kind]))
    return factory(**kwargs)


def snapshot() -> dict[str, list[str]]:
    """All registered providers, for ``lisan providers`` and the API."""
    _ensure_builtins()
    _load_entry_points()
    return {kind: sorted(names) for kind, names in _REGISTRY.items()}


def clear(kind: str | None = None) -> None:
    """Reset the registry. Test-support only."""
    global _ENTRY_POINTS_LOADED
    if kind is None:
        for entries in _REGISTRY.values():
            entries.clear()
        _ENTRY_POINTS_LOADED = False
    else:
        _REGISTRY[kind].clear()


__all__ = ["KINDS", "available", "clear", "create", "register", "snapshot"]
