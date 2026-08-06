"""The analysis pipeline.

Wires the stages together:

    source -> media -> audio -> transcript -> language -> normalise ->
    segment -> tokenise -> morphology -> gloss -> translate -> context ->
    passage insight -> document

Two properties matter more than anything else here:

**Graceful degradation.** Only media, audio and transcription are essential.
Every later stage can fail or be skipped, and the pipeline still returns a
usable document with the completed parts intact and an honest record of what
was skipped. A missing LLM costs you explanations, not your transcript.

**Provenance discipline.** Deterministic analysis is never overwritten by the
LLM. The merge in :meth:`_merge_llm_words` only fills empty fields. This is
the mechanism behind the brief's hallucination-control requirement.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from lisan.config.settings import Settings, get_settings
from lisan.domain.models import (
    Attributed,
    Evidence,
    LanguageInfo,
    LearningDocument,
    Line,
    MediaInfo,
    Script,
    TimeSpan,
    Token,
    Translation,
    VocabularyEntry,
)
from lisan.errors import LisanError, MediaError
from lisan.languages.base import BaseLanguageProcessor, get_processor
from lisan.pipeline import prompts
from lisan.pipeline.events import ProgressEvent, ProgressReporter, Stage
from lisan.pipeline.segmentation import SegmentedLine, segment_transcript
from lisan.providers import registry
from lisan.providers.base import (
    LLMMessage,
    MediaAsset,
    MorphologyResult,
    TranscriptionResult,
)

logger = logging.getLogger(__name__)

#: ISO code -> display name, for prompts and document metadata.
LANGUAGE_NAMES: dict[str, str] = {
    "ar": "Arabic",
    "en": "English",
    "ur": "Urdu",
    "fa": "Persian",
    "tr": "Turkish",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "id": "Indonesian",
    "ms": "Malay",
    "he": "Hebrew",
    "hi": "Hindi",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}

#: Languages written right-to-left in the Arabic script.
_ARABIC_SCRIPT = frozenset({"ar", "fa", "ur", "ps", "sd", "ku"})


class Pipeline:
    """Runs the full analysis. Shared verbatim by the CLI and the API."""

    def __init__(
        self,
        settings: Settings | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.reporter = ProgressReporter(progress)
        self._llm: Any = None
        self._llm_checked = False

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def run(self, origin: str, workdir: Path | None = None) -> LearningDocument:
        """Process a URL or local path into a finished document."""
        workdir = workdir or self.settings.storage.data_dir / "tmp"
        workdir.mkdir(parents=True, exist_ok=True)

        media = self._fetch(origin, workdir)
        audio = self._extract_audio(media, workdir)
        transcript = self._transcribe(audio)
        return self._analyze(media, transcript)

    def run_from_transcript(
        self, text: str, language: str | None = None, title: str = "Transcript"
    ) -> LearningDocument:
        """Analyze text directly, skipping media and ASR.

        Backs ``lisan analyze --text`` and the web UI's edit-then-reanalyze
        flow, which the brief requires for correcting bad transcription.
        """
        from lisan.providers.base import TranscriptSegment

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        segments = [
            TranscriptSegment(text=line, start=float(i), end=float(i + 1))
            for i, line in enumerate(lines)
        ]
        transcript = TranscriptionResult(
            segments=segments,
            language=language or self.settings.pipeline.language,
            model_id="user-supplied",
        )
        media = MediaAsset(
            path=Path(), origin="(text input)", title=title, source_type="text"
        )
        return self._analyze(media, transcript, timed=False)

    # ------------------------------------------------------------------
    # Media stages (essential -- failures here are fatal)
    # ------------------------------------------------------------------

    def _fetch(self, origin: str, workdir: Path) -> MediaAsset:
        self.reporter.start_stage(Stage.FETCHING)
        started = time.monotonic()

        source = self._select_media_source(origin)
        if source is None:
            raise MediaError(
                f"Could not work out how to read '{origin}'.",
                remedy=(
                    "Pass a path to a local audio/video file, or an http(s) URL.\n"
                    "For URLs, install the downloader:  pip install 'lisan[download]'"
                ),
            )

        available, reason = source.is_available()
        if not available:
            raise MediaError(f"Cannot fetch this input: {reason}", remedy=reason)

        if hasattr(source, "fetch") and source.name == "yt-dlp":
            asset = source.fetch(
                origin, workdir, progress=self.reporter.substage("Downloading media")
            )
        else:
            asset = source.fetch(origin, workdir)

        self.reporter.update(1.0, f"Fetched: {asset.title or origin}")
        self._last_duration = int((time.monotonic() - started) * 1000)
        return asset

    def _select_media_source(self, origin: str) -> Any:
        """Pick the first registered source that recognises this input."""
        if self.settings.offline and origin.startswith(("http://", "https://")):
            raise MediaError(
                "Offline mode is enabled, so URLs cannot be downloaded.",
                remedy="Unset LISAN_OFFLINE, or pass a local file instead.",
            )

        media_config = self.settings.media
        candidates = [
            ("local-file", {}),
            (
                "url",
                {
                    "audio_format": media_config.ytdlp_format,
                    "cookies_file": media_config.cookies_file,
                    "timeout": media_config.download_timeout,
                    "max_duration": media_config.max_duration_seconds,
                },
            ),
        ]
        for name, kwargs in candidates:
            try:
                source = registry.create("media", name, **kwargs)
            except Exception:
                continue
            if source.can_handle(origin):
                return source
        return None

    def _extract_audio(self, media: MediaAsset, workdir: Path) -> Any:
        self.reporter.start_stage(Stage.EXTRACTING_AUDIO)
        extractor = registry.create(
            "audio", "ffmpeg", sample_rate=self.settings.media.sample_rate
        )
        available, _reason = extractor.is_available()
        if not available:
            from lisan.errors import FFMPEG_HINT, DependencyMissingError

            raise DependencyMissingError.binary("ffmpeg", FFMPEG_HINT)

        audio = extractor.extract(media, workdir)
        self.reporter.update(1.0, f"Extracted {audio.duration:.0f}s of audio")
        return audio

    def _transcribe(self, audio: Any) -> TranscriptionResult:
        self.reporter.start_stage(Stage.TRANSCRIBING)
        config = self.settings.transcription

        provider = registry.create(
            "transcription",
            config.provider,
            model=config.model,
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

        available, reason = provider.is_available()
        if not available:
            from lisan.errors import TranscriptionError

            raise TranscriptionError(
                "The speech recognition backend is not available.", remedy=reason
            )

        language = config.language
        if language in (None, "", "auto"):
            language = None
            if self.settings.pipeline.language not in ("auto", ""):
                language = self.settings.pipeline.language

        return provider.transcribe(
            audio, language=language, progress=self.reporter.substage("Transcribing")
        )

    # ------------------------------------------------------------------
    # Analysis stages (all optional -- degrade rather than fail)
    # ------------------------------------------------------------------

    def _analyze(
        self,
        media: MediaAsset,
        transcript: TranscriptionResult,
        timed: bool = True,
    ) -> LearningDocument:
        document = self._new_document(media, transcript, timed)
        processor = get_processor(document.language.code)

        lines = self._build_lines(transcript, processor, timed)
        document.lines = lines
        if not lines:
            document.warnings.append("No analysable lines were produced.")
            return document

        self._run_stage(
            document, Stage.ANALYZING, "morphology", lambda: self._morphology(document, processor)
        )
        self._run_stage(
            document,
            Stage.TRANSLATING,
            "llm-analysis",
            lambda: self._llm_analysis(document, processor),
        )
        if self.settings.pipeline.passage_insight:
            self._run_stage(
                document,
                Stage.SUMMARIZING,
                "llm-insight",
                lambda: self._passage_insight(document),
            )
        if self.settings.pipeline.vocabulary:
            self._run_stage(
                document,
                Stage.SUMMARIZING,
                "vocabulary",
                lambda: self._vocabulary(document),
            )

        self.reporter.start_stage(Stage.RENDERING)
        self.reporter.complete("Analysis complete")
        return document

    def _run_stage(
        self,
        document: LearningDocument,
        stage: Stage,
        provider_name: str,
        work: Callable[[], None],
    ) -> None:
        """Run an optional stage, recording the outcome either way.

        A failure here is recorded and the pipeline continues, because a
        partial document is far more useful than an exception.
        """
        self.reporter.start_stage(stage)
        started = time.monotonic()
        try:
            work()
        except LisanError as exc:
            elapsed = int((time.monotonic() - started) * 1000)
            document.add_step(
                stage.value, provider_name, "degraded", elapsed, exc.message
            )
            document.warnings.append(f"{stage.label} was skipped: {exc.message}")
            logger.warning("Stage %s degraded: %s", stage.value, exc.message)
            if not self.settings.pipeline.continue_on_stage_error:
                raise
        except Exception as exc:  # unexpected: log loudly, keep going
            elapsed = int((time.monotonic() - started) * 1000)
            document.add_step(stage.value, provider_name, "failed", elapsed, str(exc))
            document.warnings.append(f"{stage.label} failed: {exc}")
            logger.exception("Stage %s failed", stage.value)
            if not self.settings.pipeline.continue_on_stage_error:
                raise
        else:
            elapsed = int((time.monotonic() - started) * 1000)
            document.add_step(stage.value, provider_name, "ok", elapsed)

    # -- document construction -------------------------------------------

    def _new_document(
        self, media: MediaAsset, transcript: TranscriptionResult, timed: bool
    ) -> LearningDocument:
        code = (transcript.language or "und").lower()
        language = LanguageInfo(
            code=code,
            name=LANGUAGE_NAMES.get(code, code.upper()),
            script=Script.ARABIC if code in _ARABIC_SCRIPT else Script.LATIN,
            confidence=transcript.language_confidence,
            detector=transcript.model_id,
        )

        document = LearningDocument(
            title=media.title or "Untitled",
            media=MediaInfo(
                origin=media.origin,
                title=media.title,
                uploader=media.uploader,
                duration=media.duration or transcript.duration,
                source_type=media.source_type,
                local_only=media.local_only,
            ),
            language=language,
            target_language=self.settings.pipeline.target_language,
        )
        document.add_step("transcription", transcript.model_id, "ok")
        return document

    def _build_lines(
        self,
        transcript: TranscriptionResult,
        processor: BaseLanguageProcessor,
        timed: bool,
    ) -> list[Line]:
        """Segment and tokenise, preserving timestamps."""
        self.reporter.start_stage(Stage.SEGMENTING)
        config = self.settings.pipeline

        segmented: list[SegmentedLine] = segment_transcript(
            transcript.segments,
            processor,
            max_words=config.max_line_words,
            min_chars=config.min_line_chars,
            resegment=config.resegment,
        )

        self.reporter.start_stage(Stage.TOKENIZING)
        lines: list[Line] = []
        for index, item in enumerate(segmented):
            line = Line(
                index=index,
                text=item.text,
                normalized_text=processor.normalize(item.text),
                span=TimeSpan(start=item.start, end=item.end) if timed else None,
                asr_confidence=item.confidence,
            )
            line.tokens = processor.build_tokens(line, item.words if timed else None)
            lines.append(line)
            if segmented:
                self.reporter.update((index + 1) / len(segmented), "Tokenizing")
        return lines

    # -- deterministic morphology ----------------------------------------

    def _morphology(
        self, document: LearningDocument, processor: BaseLanguageProcessor
    ) -> None:
        """Attach rule-based analysis. Results are DETERMINISTIC evidence."""
        config = self.settings.linguistics
        if config.morphology_provider in ("null", "none", ""):
            return

        code = document.language.code
        try:
            morphology = registry.create(
                "morphology",
                config.morphology_provider,
                database=config.morphology_database,
            )
        except Exception as exc:
            document.warnings.append(f"Morphology unavailable: {exc}")
            return

        if code not in getattr(morphology, "languages", ()):
            document.warnings.append(
                f"No morphological analyzer for {document.language.name}; "
                "word analysis will rely on the language model."
            )
            morphology = None

        available = True
        if morphology is not None:
            available, reason = morphology.is_available()
            if not available:
                document.warnings.append(f"Morphology unavailable: {reason}")

        transliterator = self._make_transliterator(processor)

        total = len(document.lines)
        for index, line in enumerate(document.lines):
            surfaces = [t.surface for t in line.tokens]
            results: list[MorphologyResult] = []
            if morphology is not None and available:
                try:
                    results = morphology.analyze(surfaces, code)
                except Exception as exc:
                    logger.warning("Morphology failed on line %d: %s", index, exc)

            for position, token in enumerate(line.tokens):
                result = results[position] if position < len(results) else None
                if result is not None:
                    self._apply_morphology(token, result, morphology.name)
                if transliterator is not None:
                    self._apply_transliteration(
                        token, transliterator, processor, morphology, code
                    )

            if transliterator is not None:
                line.transliteration = Attributed(
                    value=" ".join(
                        str(t.transliteration.value)
                        for t in line.tokens
                        if t.transliteration is not None
                    ).strip(),
                    evidence=Evidence.deterministic(transliterator.name),
                )
            self.reporter.update((index + 1) / total, "Analyzing morphology")

    def _make_transliterator(self, processor: BaseLanguageProcessor) -> Any:
        if not processor.needs_transliteration:
            return None
        try:
            return registry.create(
                "transliteration",
                "builtin",
                scheme=self.settings.linguistics.transliteration_scheme,
            )
        except Exception:
            return None

    def _apply_morphology(
        self, token: Token, result: MorphologyResult, producer: str
    ) -> None:
        """Copy analyzer output onto the token as DETERMINISTIC evidence."""
        evidence = Evidence.deterministic(
            producer, score=result.confidence, alternatives=result.alternatives
        )

        if result.normalized:
            token.normalized = result.normalized
        if result.lemma:
            token.lemma = Attributed(value=result.lemma, evidence=evidence)
        if result.root:
            token.root = Attributed(value=result.root, evidence=evidence)
        if result.part_of_speech is not None:
            token.part_of_speech = Attributed(
                value=result.part_of_speech, evidence=evidence
            )
        if result.morphology:
            token.morphology = Attributed(value=result.morphology, evidence=evidence)
        if result.gloss:
            # A lexicon gloss is a dictionary meaning, not a contextual one.
            token.literal_meaning = Attributed(value=result.gloss, evidence=evidence)
        if result.clitics:
            token.clitics = result.clitics
        if result.features:
            token.features.update(result.features)

    def _apply_transliteration(
        self,
        token: Token,
        transliterator: Any,
        processor: BaseLanguageProcessor,
        morphology: Any,
        code: str,
    ) -> None:
        """Romanise a token, using its segmentation when available."""
        try:
            if (
                code == "ar"
                and hasattr(processor, "segment_clitics")
                and hasattr(transliterator, "transliterate_segments")
            ):
                known = getattr(morphology, "_attested", None)
                pro, stem, enc = processor.segment_clitics(token.surface, known=known)
                text = transliterator.transliterate_segments(pro, stem, enc, code)
            else:
                text = transliterator.transliterate(token.surface, code)
        except Exception:
            return

        if text and text != token.surface:
            token.transliteration = Attributed(
                value=text, evidence=Evidence.deterministic(transliterator.name)
            )

    # -- LLM analysis ------------------------------------------------------

    def _get_llm(self) -> Any:
        """Resolve the LLM once, falling back to the null provider."""
        if self._llm_checked:
            return self._llm
        self._llm_checked = True

        config = self.settings.llm
        if config.provider in ("null", "none", ""):
            self._llm = registry.create("llm", "null")
            return self._llm

        try:
            provider = registry.create(
                "llm",
                config.provider,
                model=config.model,
                base_url=config.base_url,
                api_key=config.api_key,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                timeout=config.timeout,
                max_retries=config.max_retries,
                context_length=config.context_length,
            )
        except Exception as exc:
            logger.warning("Could not create LLM provider: %s", exc)
            self._llm = None
            return None

        available, reason = provider.is_available()
        if not available:
            logger.warning("LLM unavailable: %s", reason)
            self._llm = None
            self._llm_reason = reason
            return None

        self._llm = provider
        return provider

    def _llm_analysis(
        self, document: LearningDocument, processor: BaseLanguageProcessor
    ) -> None:
        """Generate glosses, translations and context for every line."""
        llm = self._get_llm()
        if llm is None:
            reason = getattr(self, "_llm_reason", "no language model is configured")
            document.warnings.append(
                f"Translations and explanations were skipped: {reason}"
            )
            return

        language_name = document.language.name
        target = LANGUAGE_NAMES.get(
            document.target_language, document.target_language
        )
        is_urdu = document.target_language.lower() in ("ur", "urdu")

        if is_urdu:
            system = prompts.LINE_ANALYSIS_SYSTEM_URDU
            schema = prompts.LINE_ANALYSIS_SCHEMA_URDU
        else:
            system = prompts.LINE_ANALYSIS_SYSTEM.format(target=target)
            schema = prompts.LINE_ANALYSIS_SCHEMA

        total = len(document.lines)
        done = 0

        def analyze_one(index: int) -> tuple[int, dict[str, Any] | None]:
            line = document.lines[index]
            previous = document.lines[index - 1].text if index > 0 else None
            following = (
                document.lines[index + 1].text if index + 1 < total else None
            )
            prompt = prompts.build_line_prompt(
                line, language_name,
                document.target_language,
                previous, following,
            )
            try:
                response = llm.complete(
                    [
                        LLMMessage(role="system", content=system),
                        LLMMessage(role="user", content=prompt),
                    ],
                    schema=schema
                    if self.settings.llm.structured_output
                    else None,
                )
                return index, _parse_json(response.text)
            except LisanError:
                raise
            except Exception as exc:
                logger.warning("Line %d analysis failed: %s", index, exc)
                return index, None

        # Modest concurrency: on CPU the model is the bottleneck, and too many
        # parallel requests make every one of them slower.
        workers = max(1, min(self.settings.llm.concurrency, total))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, payload in pool.map(analyze_one, range(total)):
                done += 1
                self.reporter.update(
                    done / total, f"Analyzing line {done} of {total}", line=done
                )
                if payload:
                    self._apply_line_analysis(
                        document.lines[index], payload, llm.model
                    )

    def _apply_line_analysis(
        self, line: Line, payload: dict[str, Any], model: str
    ) -> None:
        """Merge LLM output into a line without overwriting known facts."""
        evidence = Evidence.generated(model)

        literal = _clean(payload.get("literal_translation"))
        natural = _clean(payload.get("natural_translation"))
        context = _clean(payload.get("context"))

        line.translation = Translation(
            literal=Attributed(value=literal, evidence=evidence) if literal else None,
            natural=Attributed(value=natural, evidence=evidence) if natural else None,
            context=Attributed(value=context, evidence=evidence) if context else None,
        )

        # Urdu-specific: line-level deep meaning goes into notes
        line_deep = _clean(payload.get("line_deep_meaning"))
        if line_deep:
            line.notes.insert(0, line_deep)

        notes = payload.get("grammar_notes")
        if isinstance(notes, list):
            line.notes.extend([str(n).strip() for n in notes if str(n).strip()][:4])

        uncertain = {
            str(w).strip() for w in payload.get("uncertain_words", []) if str(w).strip()
        }
        self._merge_llm_words(line, payload.get("words", []), model, uncertain)

    def _merge_llm_words(
        self,
        line: Line,
        entries: Any,
        model: str,
        uncertain: set[str],
    ) -> None:
        """Fill empty token fields from the LLM. Never overwrite.

        This is the core hallucination guard. Deterministic morphology always
        wins; the model may only supply what the analyzer left blank, and
        anything it flagged as uncertain is marked as such.
        """
        if not isinstance(entries, list):
            return

        by_surface: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if isinstance(entry, dict):
                surface = str(entry.get("surface", "")).strip()
                if surface:
                    by_surface.setdefault(surface, entry)

        for position, token in enumerate(line.tokens):
            entry = by_surface.get(token.surface)
            if entry is None and position < len(entries):
                candidate = entries[position]
                # Positional fallback, but only when the surface agrees.
                if isinstance(candidate, dict) and str(
                    candidate.get("surface", "")
                ).strip() in ("", token.surface):
                    entry = candidate
            if entry is None:
                continue

            flagged = token.surface in uncertain
            evidence = Evidence.generated(
                model,
                score=0.4 if flagged else None,
                note="model flagged this as uncertain" if flagged else None,
            )

            # Only fill gaps. A lexicon gloss is not replaced by a guess.
            if token.literal_meaning is None:
                literal = _clean(entry.get("literal_meaning"))
                if literal:
                    token.literal_meaning = Attributed(value=literal, evidence=evidence)

            # Contextual meaning is inherently interpretive, so it is always
            # the model's to provide.
            contextual = _clean(entry.get("contextual_meaning"))
            if contextual:
                token.contextual_meaning = Attributed(
                    value=contextual, evidence=evidence
                )

            # Urdu-specific extended fields -> stored in Token.features
            root_letters = _clean(entry.get("root_letters"))
            if root_letters:
                token.features["root_letters"] = root_letters

            roman_urdu = _clean(entry.get("roman_urdu"))
            if roman_urdu:
                token.features["roman_urdu"] = roman_urdu

            deep_meaning = _clean(entry.get("deep_meaning"))
            if deep_meaning:
                token.features["deep_meaning"] = deep_meaning

            note = _clean(entry.get("notes"))
            if note and not token.notes:
                token.notes = note

    # -- passage-level stages ---------------------------------------------

    def _passage_insight(self, document: LearningDocument) -> None:
        llm = self._get_llm()
        if llm is None:
            return

        target = LANGUAGE_NAMES.get(
            document.target_language, document.target_language
        )
        is_urdu = document.target_language.lower() in ("ur", "urdu")

        prompt = prompts.build_passage_prompt(
            document.lines, document.language.name,
            document.target_language,
        )

        if is_urdu:
            system_prompt = prompts.PASSAGE_INSIGHT_SYSTEM_URDU
            schema = prompts.PASSAGE_INSIGHT_SCHEMA_URDU
        else:
            system_prompt = prompts.PASSAGE_INSIGHT_SYSTEM.format(target=target)
            schema = prompts.PASSAGE_INSIGHT_SCHEMA

        response = llm.complete(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=prompt),
            ],
            schema=schema
            if self.settings.llm.structured_output
            else None,
        )

        payload = _parse_json(response.text)
        if not payload:
            return

        evidence = Evidence.generated(llm.model)
        insight = document.insight

        summary = _clean(payload.get("summary"))
        if summary:
            insight.summary = Attributed(value=summary, evidence=evidence)
        meaning = _clean(payload.get("overall_meaning"))
        if meaning:
            insight.overall_meaning = Attributed(value=meaning, evidence=evidence)

        # Urdu-specific: heart_of_text -> prepended to cultural_notes
        heart = _clean(payload.get("heart_of_text"))
        if heart:
            insight.cultural_notes.insert(0, f"❤️ اصل مفہوم (Heart of the Text)\n\n{heart}")

        insight.themes = _string_list(payload.get("themes"), limit=8)
        insight.language_notes = _string_list(payload.get("language_notes"), limit=8)
        insight.cultural_notes.extend(_string_list(payload.get("cultural_notes"), limit=8))

        title = _clean(payload.get("title"))
        if title and document.title in ("Untitled", "", None):
            document.title = title

    def _vocabulary(self, document: LearningDocument) -> None:
        """Build the vocabulary list from analysis already performed.

        Deliberately does not call the LLM again: the glosses already exist,
        and reusing them keeps the list consistent with the line-by-line
        analysis a learner just read.
        """
        counts: dict[str, VocabularyEntry] = {}

        for line, token in document.iter_tokens():
            meaning = token.display_meaning
            if meaning == "—":
                continue
            # Function words are not worth studying.
            if token.part_of_speech is not None and token.part_of_speech.value in (
                "particle",
                "adposition",
                "conjunction",
                "punctuation",
                "determiner",
            ):
                continue

            key = token.normalized or token.surface
            existing = counts.get(key)
            if existing is not None:
                existing.frequency += 1
                if line.index not in existing.line_indices:
                    existing.line_indices.append(line.index)
                continue

            counts[key] = VocabularyEntry(
                term=token.surface,
                transliteration=(
                    str(token.transliteration.value)
                    if token.transliteration is not None
                    else None
                ),
                meaning=meaning,
                part_of_speech=(
                    token.part_of_speech.value
                    if token.part_of_speech is not None
                    else None
                ),
                root=str(token.root.value) if token.root is not None else None,
                line_indices=[line.index],
                evidence=(
                    token.contextual_meaning.evidence
                    if token.contextual_meaning is not None
                    else Evidence.unknown()
                ),
            )

        # Frequent words first: they give the best return on study time.
        ranked = sorted(
            counts.values(), key=lambda e: (-e.frequency, e.term)
        )
        document.insight.vocabulary = ranked[: self.settings.pipeline.vocabulary_size]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _parse_json(text: str) -> dict[str, Any] | None:
    """Parse an LLM JSON response, tolerating markdown fences.

    Grammar-constrained backends always return clean JSON, but the fallback
    path (plain JSON mode, or a backend without schema support) sometimes
    wraps it, so both are handled.
    """
    if not text or not text.strip():
        return None
    raw = text.strip()

    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if len(lines) > 2 else lines).strip()
        if raw.startswith("json"):
            raw = raw[4:].strip()

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        # Last resort: grab the outermost JSON object.
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None

    return payload if isinstance(payload, dict) else None


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _string_list(value: Any, limit: int = 10) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


__all__ = ["LANGUAGE_NAMES", "Pipeline"]
