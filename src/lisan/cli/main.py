"""Lisan command-line interface.

Uses the same :class:`~lisan.pipeline.pipeline.Pipeline` as the web API -- no
duplicated business logic, as the brief requires.

Errors are rendered from :class:`~lisan.errors.LisanError`, so a missing
FFmpeg install prints installation instructions rather than a traceback.
Unexpected exceptions still raise normally, because those are bugs that should
be reported.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from lisan.config.settings import get_settings, reload_settings
from lisan.errors import LisanError
from lisan.pipeline.events import ProgressEvent
from lisan.render.registry import FORMATS, get_renderer

app = typer.Typer(
    name="lisan",
    help=(
        "Turn spoken Arabic (and other languages) into a structured, "
        "line-by-line learning document.\n\n"
        "Runs locally on CPU. Nothing is uploaded unless you configure a "
        "remote provider yourself."
    ),
    add_completion=True,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

console = Console()
err_console = Console(stderr=True)

models_app = typer.Typer(help="Inspect and pre-download models.")
app.add_typer(models_app, name="models")


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _fail(exc: LisanError, verbose: bool) -> None:
    """Render a user-facing error and exit non-zero."""
    err_console.print()
    err_console.print(
        Panel(
            exc.render(verbose=verbose),
            title=f"[bold red]{exc.code.replace('_', ' ').title()}[/]",
            border_style="red",
            expand=False,
        )
    )
    raise typer.Exit(code=1)


def _apply_overrides(
    model: str | None,
    llm_model: str | None,
    llm_provider: str | None,
    language: str | None,
    target: str | None,
    device: str | None,
    no_llm: bool,
) -> None:
    """Push CLI flags into settings.

    Settings remain the single source of truth; flags are just another
    configuration layer, so no downstream code needs to know about argv.
    """
    settings = reload_settings()

    if model:
        settings.transcription.model = model
    if llm_model:
        settings.llm.model = llm_model
    if llm_provider:
        settings.llm.provider = llm_provider
    if no_llm:
        settings.llm.provider = "null"
    if language:
        settings.pipeline.language = language
        settings.transcription.language = None if language == "auto" else language
    if target:
        settings.pipeline.target_language = target
        settings.translation.target_language = target
    if device:
        from lisan.config.settings import Device

        chosen = Device(device)
        settings.device = chosen
        settings.transcription.device = chosen


def _make_progress_handler(progress: Progress, task_id) -> object:
    def handle(event: ProgressEvent) -> None:
        progress.update(
            task_id,
            completed=event.progress * 100,
            description=f"[cyan]{event.message}",
        )

    return handle


# --------------------------------------------------------------------------
# process
# --------------------------------------------------------------------------


@app.command()
def process(
    source: str = typer.Argument(
        ...,
        help="A URL, or a path to a local audio/video file.",
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Where to write the document. Defaults to stdout."
    ),
    output_format: str = typer.Option(
        "markdown",
        "--format",
        "-f",
        help=f"Output format. One of: {', '.join(FORMATS)}.",
    ),
    language: str | None = typer.Option(
        None, "--language", "-l", help="Source language code, or 'auto' to detect."
    ),
    target: str | None = typer.Option(
        None, "--target", "-t", help="Language for explanations (default: en)."
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Whisper size: tiny/base/small/medium/large-v3."
    ),
    llm_model: str | None = typer.Option(None, "--llm-model", help="LLM model name."),
    llm_provider: str | None = typer.Option(
        None, "--llm-provider", help="ollama, llamacpp, openai-compatible, or null."
    ),
    device: str | None = typer.Option(
        None, "--device", "-d", help="cpu, cuda, or auto."
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Skip all model-generated content. You still get the transcript, "
        "morphology and transliteration.",
    ),
    keep_media: bool = typer.Option(
        False, "--keep-media", help="Keep the downloaded media and extracted audio."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug output."),
) -> None:
    """Process a URL or file into a learning document.

    [bold]Examples[/bold]

      lisan process lecture.mp4
      lisan process song.mp3 -o notes.md
      lisan process "https://example.com/video" --format html -o notes.html
      lisan process clip.wav --no-llm      [dim]# transcript + morphology only[/dim]

    [yellow]You are responsible for complying with the source platform's terms
    of service and with copyright law.[/yellow]
    """
    _configure_logging(verbose)
    _apply_overrides(model, llm_model, llm_provider, language, target, device, no_llm)
    settings = get_settings()
    settings.ensure_dirs()

    from lisan.pipeline.pipeline import Pipeline

    try:
        renderer = get_renderer(output_format)
    except LisanError as exc:
        _fail(exc, verbose)

    workdir = settings.storage.data_dir / "tmp"

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=28),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("[cyan]Starting", total=100)
            pipeline = Pipeline(
                settings=settings, progress=_make_progress_handler(progress, task_id)
            )
            document = pipeline.run(source, workdir=workdir)
    except LisanError as exc:
        _fail(exc, verbose)
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Cancelled.[/]")
        raise typer.Exit(code=130) from None

    text = renderer.render(document)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        _summarise(document, output)
    else:
        # Bare print, not console.print: rich would try to interpret markup
        # and mangle the document.
        sys.stdout.write(text)

    if not keep_media and settings.storage.cleanup_media:
        import shutil

        shutil.rmtree(workdir, ignore_errors=True)


@app.command()
def analyze(
    text: str | None = typer.Option(
        None, "--text", help="Text to analyze directly."
    ),
    file: Path | None = typer.Option(
        None, "--file", help="Read the text from a file."
    ),
    output: Path | None = typer.Option(None, "--output", "-o"),
    output_format: str = typer.Option("markdown", "--format", "-f"),
    language: str | None = typer.Option(
        None, "--language", "-l", help="Source language code (recommended for text)."
    ),
    target: str | None = typer.Option(None, "--target", "-t"),
    llm_model: str | None = typer.Option(None, "--llm-model"),
    llm_provider: str | None = typer.Option(None, "--llm-provider"),
    no_llm: bool = typer.Option(False, "--no-llm"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Analyze text you already have, skipping transcription.

    Useful for correcting a bad transcript and re-analyzing it, or for
    studying written text.

      lisan analyze --text "وَقُل رَّبِّ زِدْنِي عِلْمًا" -l ar
      lisan analyze --file poem.txt -l ar -o poem.md
    """
    _configure_logging(verbose)

    if text is None and file is None:
        err_console.print("[red]Provide either --text or --file.[/]")
        raise typer.Exit(code=2)
    if file is not None:
        if not file.exists():
            err_console.print(f"[red]File not found:[/] {file}")
            raise typer.Exit(code=2)
        text = file.read_text(encoding="utf-8")

    if not text or not text.strip():
        err_console.print("[red]The input text is empty.[/]")
        raise typer.Exit(code=2)

    _apply_overrides(None, llm_model, llm_provider, language, target, None, no_llm)
    settings = get_settings()
    settings.ensure_dirs()

    from lisan.pipeline.pipeline import Pipeline

    try:
        renderer = get_renderer(output_format)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=28),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("[cyan]Starting", total=100)
            pipeline = Pipeline(
                settings=settings, progress=_make_progress_handler(progress, task_id)
            )
            document = pipeline.run_from_transcript(
                text,
                language=language if language not in (None, "auto") else None,
                title=file.stem if file else "Text",
            )
    except LisanError as exc:
        _fail(exc, verbose)

    rendered = renderer.render(document)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        _summarise(document, output)
    else:
        sys.stdout.write(rendered)


def _summarise(document, output: Path) -> None:
    """Print a short report after writing a file."""
    console.print()
    console.print(f"[green]✓[/] Wrote [bold]{output}[/]")
    console.print(
        f"  {document.line_count} lines, {document.total_tokens} words, "
        f"{document.language.name}"
    )
    if document.review_count:
        console.print(
            f"  [yellow]{document.review_count} word(s) flagged uncertain[/]"
        )
    for warning in document.warnings:
        console.print(f"  [yellow]![/] {warning}")


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


@app.command()
def doctor(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Check your installation and report anything missing.

    Run this first when something is not working.
    """
    _configure_logging(verbose)
    settings = get_settings()

    console.print()
    console.print("[bold]Lisan environment check[/]")
    console.print()

    table = Table(show_header=True, header_style="bold")
    table.add_column("Component")
    table.add_column("Status", width=9)
    table.add_column("Detail")

    problems: list[str] = []

    # Core runtime
    import platform

    table.add_row("Python", "[green]ok[/]", platform.python_version())

    # FFmpeg
    import shutil

    if shutil.which("ffmpeg"):
        table.add_row("FFmpeg", "[green]ok[/]", shutil.which("ffmpeg") or "")
    else:
        table.add_row("FFmpeg", "[red]missing[/]", "Required for audio extraction")
        problems.append("ffmpeg")

    # Providers
    from lisan.providers import registry

    checks = [
        ("Transcription", "transcription", settings.transcription.provider, {}),
        ("Morphology", "morphology", settings.linguistics.morphology_provider, {}),
        (
            "LLM",
            "llm",
            settings.llm.provider,
            {"model": settings.llm.model, "base_url": settings.llm.base_url},
        ),
    ]
    for label, kind, name, kwargs in checks:
        try:
            provider = registry.create(kind, name, **kwargs)
            ok, reason = provider.is_available()
        except Exception as exc:
            ok, reason = False, str(exc)
        if ok:
            table.add_row(label, "[green]ok[/]", name)
        else:
            table.add_row(label, "[yellow]unavailable[/]", (reason or "")[:64])
            problems.append(label.lower())

    # Downloader is optional
    try:
        url_source = registry.create("media", "url")
        ok, reason = url_source.is_available()
        table.add_row(
            "URL download",
            "[green]ok[/]" if ok else "[dim]optional[/]",
            "yt-dlp" if ok else "Install: pip install 'lisan[download]'",
        )
    except Exception:
        table.add_row("URL download", "[dim]optional[/]", "not installed")

    console.print(table)
    console.print()
    console.print(f"[dim]Data directory:[/] {settings.storage.data_dir}")
    console.print(
        f"[dim]Device:[/] {settings.device.value}  "
        f"[dim]Whisper:[/] {settings.transcription.model}  "
        f"[dim]LLM:[/] {settings.llm.model}"
    )

    if problems:
        console.print()
        if "ffmpeg" in problems:
            from lisan.errors import FFMPEG_HINT

            console.print(Panel(FFMPEG_HINT, title="Install FFmpeg", expand=False))
        if "llm" in problems:
            console.print(
                Panel(
                    "Start a local model server:\n"
                    "    ollama serve\n"
                    f"    ollama pull {settings.llm.model}\n\n"
                    "Or run without one:  lisan process <input> --no-llm",
                    title="Language model",
                    expand=False,
                )
            )
        if "transcription" in problems:
            console.print(
                Panel(
                    "Install the speech recognition backend:\n"
                    "    pip install 'lisan[asr]'",
                    title="Transcription",
                    expand=False,
                )
            )
        raise typer.Exit(code=1)

    console.print()
    console.print("[green]Everything looks good.[/]")


@app.command()
def providers() -> None:
    """List every available provider, grouped by kind."""
    from lisan.providers import registry

    console.print()
    for kind, names in registry.snapshot().items():
        console.print(f"[bold]{kind}[/]")
        for name in names:
            console.print(f"  {name}")
        console.print()


@app.command()
def languages() -> None:
    """List supported languages."""
    from lisan.languages.base import supported_languages

    table = Table(show_header=True, header_style="bold")
    table.add_column("Code")
    table.add_column("Language")
    table.add_column("Script")
    table.add_column("Direction")
    table.add_column("Transliteration")

    for info in supported_languages():
        table.add_row(
            str(info["code"]),
            str(info["name"]),
            str(info["script"]),
            "RTL" if info["rtl"] else "LTR",
            "yes" if info["needs_transliteration"] else "—",
        )

    console.print()
    console.print(table)
    console.print()
    console.print(
        "[dim]Unlisted languages still work: transcription, segmentation and "
        "model-generated translation all run, without language-specific "
        "morphology.[/]"
    )


@app.command()
def config() -> None:
    """Show the resolved configuration."""
    settings = get_settings()
    console.print()
    console.print_json(settings.model_dump_json(indent=2))


@models_app.command("download")
def models_download(
    model: str | None = typer.Option(
        None, "--model", "-m", help="Whisper size (default: from configuration)."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show the underlying error on failure."
    ),
) -> None:
    """Pre-download the Whisper model so later runs work offline."""
    settings = get_settings()
    name = model or settings.transcription.model

    console.print(f"Downloading Whisper '[bold]{name}[/]'...")
    from lisan.providers import registry

    config = settings.transcription
    try:
        provider = registry.create(
            "transcription",
            config.provider,
            model=name,
            device=config.device.value,
            compute_type=config.compute_type.value,
            cpu_threads=config.cpu_threads,
            beam_size=config.beam_size,
            word_timestamps=config.word_timestamps,
            vad_filter=config.vad_filter,
            initial_prompt=config.initial_prompt,
            download_root=config.download_root,
            python_exe=config.openai_python,
        )
        ok, reason = provider.is_available()
        if not ok:
            err_console.print(f"[red]{reason}[/]")
            raise typer.Exit(code=1)
        provider._load()
    except LisanError as exc:
        _fail(exc, verbose)

    console.print("[green]✓[/] Model ready. Lisan can now run offline.")


@models_app.command("list")
def models_list() -> None:
    """Show which models are installed."""
    settings = get_settings()
    console.print()
    console.print("[bold]Whisper[/]")
    console.print(f"  configured: {settings.transcription.model}")
    cache = settings.transcription.download_root or (
        Path.home() / ".cache" / "huggingface" / "hub"
    )
    console.print(f"  cache: {cache}")

    console.print()
    console.print("[bold]Language models[/]")
    from lisan.providers import registry

    try:
        provider = registry.create(
            "llm",
            settings.llm.provider,
            model=settings.llm.model,
            base_url=settings.llm.base_url,
        )
        installed = getattr(provider, "list_models", lambda: [])()
        if installed:
            for name in installed:
                marker = " [green](configured)[/]" if name == settings.llm.model else ""
                console.print(f"  {name}{marker}")
        else:
            console.print("  [dim]none found -- is the server running?[/]")
    except Exception as exc:
        console.print(f"  [dim]{exc}[/]")


@app.command()
def serve(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port", "-p"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes."),
) -> None:
    """Start the web API and UI backend."""
    settings = get_settings()
    settings.ensure_dirs()

    try:
        import uvicorn
    except ImportError:
        err_console.print(
            "[red]The web server needs extra packages.[/]\n"
            "Install them with:  pip install 'lisan[api]'"
        )
        raise typer.Exit(code=1) from None

    bind_host = host or settings.api.host
    bind_port = port or settings.api.port

    console.print()
    console.print(f"[green]Lisan API[/] on http://{bind_host}:{bind_port}")
    console.print(f"[dim]Docs:[/] http://{bind_host}:{bind_port}/docs")
    from lisan.api.app import _resolve_web_out

    if _resolve_web_out() is not None:
        console.print(f"[dim]UI:[/]  http://{bind_host}:{bind_port}/")
    else:
        console.print(
            "[dim]UI not built — run[/] npm run build [dim]in[/] apps/web "
            "[dim]then restart, or use[/] npm run dev [dim]on :3000[/]"
        )
    console.print()

    uvicorn.run(
        "lisan.api.app:app",
        host=bind_host,
        port=bind_port,
        reload=reload,
        log_level=settings.log_level.lower(),
    )


@app.command()
def version() -> None:
    """Show the installed version."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        installed = pkg_version("lisan")
    except PackageNotFoundError:
        installed = "unknown (not installed)"
    console.print(f"lisan {installed}")


if __name__ == "__main__":  # pragma: no cover
    app()
