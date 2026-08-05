"""Built-in Arabic morphological analyzer.

The default morphology provider. It is rule-based, dependency-free and
carries this project's permissive licence -- unlike CAMeL Tools, whose CALIMA
databases are GPL v2 (see :mod:`lisan.providers.linguistics.camel`).

Scope is intentionally modest. It reliably identifies:

* clitics (وَ، الـ، بِـ، ـهُ، ـنِي …)
* closed-class words via the curated lexicon
* common morphological patterns (broken plurals, participles, maṣdar forms)
* the triliteral root for known entries

Anything it cannot establish is returned as ``None``, never guessed. Those
gaps are filled later by the LLM and marked as MODEL evidence, so a learner
can always tell which claims are rule-derived and which are generated.
"""

from __future__ import annotations

import re

from lisan.domain.models import PartOfSpeech
from lisan.languages.arabic import (
    ENCLITICS,
    PROCLITICS,
    ArabicProcessor,
)
from lisan.providers.base import MorphologyResult
from lisan.providers.linguistics import arabic_lexicon as lex
from lisan.providers.registry import register

_PROCLITIC_GLOSS = dict(PROCLITICS)
_ENCLITIC_GLOSS = dict(ENCLITICS)

#: Verb-prefix letters for the imperfect (المضارع): أ ن ي ت.
_IMPERFECT_PREFIXES = "انيت"

#: (regex, description, part of speech). Matched against the normalised,
#: clitic-stripped stem. Ordered: the first match wins, so more specific
#: patterns come first.
_PATTERNS: tuple[tuple[re.Pattern[str], str, PartOfSpeech], ...] = (
    # Form X verbal noun: استفعال
    (re.compile(r"^است.{3}ا.$"), "verbal noun (maṣdar), form X", PartOfSpeech.NOUN),
    # Form X perfect verb: استفعل
    (re.compile(r"^است...$"), "perfect verb, form X", PartOfSpeech.VERB),
    # Active participle of derived forms: مُفعِل / مُتَفَعِّل
    (re.compile(r"^مت.{3,4}$"), "participle, form V/VI", PartOfSpeech.ADJ),
    # Noun/participle of place or instrument: مفعل / مفعلة
    (re.compile(r"^م.{3}ه$"), "noun of place/instance (feminine)", PartOfSpeech.NOUN),
    (re.compile(r"^م.{3}$"), "noun of place/instrument or participle", PartOfSpeech.NOUN),
    # Active participle form I: فاعل
    (re.compile(r"^.ا..$"), "active participle (fāʿil) or form III verb", PartOfSpeech.ADJ),
    # Passive participle form I: مفعول
    (re.compile(r"^م..و.$"), "passive participle (mafʿūl)", PartOfSpeech.ADJ),
    # Intensive adjective: فعيل
    (re.compile(r"^..ي.$"), "adjective (faʿīl pattern)", PartOfSpeech.ADJ),
    # Elative/comparative: أفعل
    (re.compile(r"^ا...$"), "elative (afʿal) or form IV verb", PartOfSpeech.ADJ),
    # Form II verbal noun: تفعيل
    (re.compile(r"^ت..ي.$"), "verbal noun (maṣdar), form II", PartOfSpeech.NOUN),
    # Broken plural: فعال / فعول
    (re.compile(r"^..ا.$"), "noun, possibly a broken plural (fiʿāl)", PartOfSpeech.NOUN),
    (re.compile(r"^..و.$"), "noun, possibly a broken plural (fuʿūl)", PartOfSpeech.NOUN),
)

#: Suffixes that reveal grammatical number/gender on nouns.
_NOMINAL_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ات", "feminine sound plural"),
    ("ون", "masculine sound plural (nominative)"),
    ("ين", "masculine sound plural (genitive/accusative) or dual"),
    ("ان", "dual (nominative)"),
    ("ه", "feminine singular ending (tāʾ marbūṭa)"),
)


class BuiltinArabicMorphology:
    """Rule-based Arabic analyzer with no external dependencies."""

    name = "builtin-arabic"
    languages = ("ar",)

    def __init__(self) -> None:
        self._proc = ArabicProcessor()

    def is_available(self) -> tuple[bool, str | None]:
        # Pure Python and no data files: always usable.
        return True, None

    def analyze(self, tokens: list[str], language: str = "ar") -> list[MorphologyResult]:
        return [self.analyze_word(t) for t in tokens]

    def analyze_word(self, surface: str) -> MorphologyResult:
        """Analyze one word, leaving unknown fields as ``None``."""
        proc = self._proc
        normalized = proc.normalize(surface)

        result = MorphologyResult(surface=surface, normalized=normalized)
        if not normalized:
            return result

        # Non-Arabic tokens (Latin words, digits) pass through untouched.
        if not proc.is_arabic_token(surface):
            if surface.isdigit():
                result.part_of_speech = PartOfSpeech.NUM
                result.morphology = "numeral"
                result.confidence = 1.0
            return result

        # 1. Whole-word lexicon hit: the strongest signal available.
        readings = lex.lookup_all(normalized)
        if readings:
            self._apply_reading(result, normalized, readings, base_confidence=0.95)
            self._note_vocalisation(result, surface)
            return result

        # 1b. Accusative indefinite (tanwīn fatḥ) is written with a trailing
        # silent alif: عِلْمًا -> علم. Strip it and retry.
        #
        # Tanwīn is nominal inflection, so it is positive syntactic evidence
        # that a homograph like علم is the *noun* "knowledge", not the verb
        # "knew". This is a small but real piece of disambiguation that costs
        # nothing and materially improves the gloss.
        detanween = self._strip_tanween_alif(surface, normalized)
        if detanween is not None:
            readings = lex.lookup_all(detanween)
            if readings:
                self._apply_reading(
                    result,
                    detanween,
                    readings,
                    base_confidence=0.9,
                    prefer=PartOfSpeech.NOUN,
                    extra_morphology="indefinite accusative (tanwīn fatḥ)",
                )
                self._note_vocalisation(result, surface)
                return result

        # 2. Split clitics, then retry the lexicon on the bare stem.
        # The lexicon acts as the arbiter for short stems, so وَقُل splits
        # into وَ + قُل while a genuine word starting with و stays whole.
        proclitics, stem, enclitics = proc.segment_clitics(surface, known=self._attested)
        stem_norm = proc.normalize(stem)
        clitic_notes = self._describe_clitics(proclitics, enclitics)
        result.clitics = [*proclitics, *enclitics]

        stem_readings = lex.lookup_all(stem_norm) if stem_norm != normalized else ()
        if stem_readings:
            self._apply_reading(
                result,
                stem_norm,
                stem_readings,
                base_confidence=0.85,
                extra_morphology=clitic_notes,
            )
            # Re-wrap the gloss with the clitic meanings, e.g. "and say!".
            result.gloss = self._compose_gloss(
                proclitics, stem_readings[0][0], enclitics
            )
            result.features["stem"] = stem
            self._note_vocalisation(result, surface)
            return result

        # 3. No lexicon entry: infer structure only. No gloss is invented.
        result.lemma = stem_norm or normalized
        if stem_norm:
            result.features["stem"] = stem

        pattern_desc, pattern_pos, alternatives = self._match_pattern(stem_norm or normalized)
        nominal = self._nominal_suffix(stem_norm or normalized)

        parts = [p for p in (pattern_desc, nominal, clitic_notes) if p]
        if parts:
            result.morphology = "; ".join(parts)
            result.part_of_speech = pattern_pos
            result.alternatives = alternatives
            # Pattern matching is suggestive, not decisive: Arabic patterns are
            # heavily ambiguous without vocalisation.
            result.confidence = 0.45 if alternatives else 0.55
        else:
            result.confidence = 0.2

        self._note_vocalisation(result, surface)
        return result

    # -- helpers ----------------------------------------------------------

    def _attested(self, bare_stem: str) -> bool:
        """Whether the lexicon vouches for a bare (undiacritised) stem.

        Used by clitic segmentation to authorise splits that would otherwise
        leave a suspiciously short remainder.
        """
        return lex.is_attested(bare_stem)

    def _apply_reading(
        self,
        result: MorphologyResult,
        lemma: str,
        readings: tuple[tuple[str, PartOfSpeech, str], ...],
        *,
        base_confidence: float,
        prefer: PartOfSpeech | None = None,
        extra_morphology: str | None = None,
    ) -> None:
        """Populate ``result`` from lexicon readings, preserving ambiguity.

        When several readings exist, the rivals are recorded in
        :attr:`MorphologyResult.alternatives` and confidence is reduced, so
        the renderer can flag the word instead of asserting one sense.
        """
        chosen = readings[0]
        disambiguated = False
        if prefer is not None:
            for reading in readings:
                if reading[1] is prefer:
                    chosen = reading
                    # Morphological evidence settled the ambiguity, so the
                    # rival readings are genuinely excluded rather than merely
                    # deprioritised.
                    disambiguated = True
                    break

        gloss, pos, morph = chosen
        result.gloss = gloss
        result.part_of_speech = pos
        result.lemma = lemma
        result.root = lex.root_for(lemma)
        result.morphology = "; ".join(
            part for part in (morph, extra_morphology) if part
        )

        others = [r for r in readings if r is not chosen]
        if others and not disambiguated:
            result.alternatives = [f"{g} ({p.value})" for g, p, _ in others]
            # An unresolved homograph is genuinely less certain.
            result.confidence = min(base_confidence, 0.6)
        else:
            result.confidence = base_confidence

    def _strip_tanween_alif(self, surface: str, normalized: str) -> str | None:
        """Drop the silent alif of tanwīn fatḥ, e.g. عِلْمًا -> علم.

        Only applies when the word actually carries fatḥatān (ً) or is
        undiacritised. A word written with an explicit final long vowel and
        different diacritics is left alone.

        :returns: the shortened form, or ``None`` if the rule does not apply.
        """
        if len(normalized) < 4 or not normalized.endswith("ا"):
            return None
        # With diacritics present, require the tanwīn mark itself.
        if self._proc.has_tashkeel(surface) and "ً" not in surface:
            return None
        return normalized[:-1]

    def _describe_clitics(self, proclitics: list[str], enclitics: list[str]) -> str:
        parts: list[str] = []
        for form in proclitics:
            gloss = _PROCLITIC_GLOSS.get(form)
            if gloss:
                parts.append(f"prefix {form}- ({gloss})")
        for form in enclitics:
            gloss = _ENCLITIC_GLOSS.get(form)
            if gloss:
                parts.append(f"suffix -{form} ({gloss})")
        return ", ".join(parts)

    def _compose_gloss(
        self, proclitics: list[str], stem_gloss: str, enclitics: list[str]
    ) -> str:
        """Build a gloss like "and say" or "my Lord" from the parts."""
        prefix = " ".join(
            _PROCLITIC_GLOSS[p] for p in proclitics if p in _PROCLITIC_GLOSS
        )
        suffix = " ".join(_ENCLITIC_GLOSS[e] for e in enclitics if e in _ENCLITIC_GLOSS)
        pieces = [p for p in (prefix, stem_gloss) if p]
        gloss = " ".join(pieces)
        if suffix:
            gloss = f"{gloss} ({suffix})"
        return gloss

    def _match_pattern(
        self, stem: str
    ) -> tuple[str | None, PartOfSpeech | None, list[str]]:
        """Match a morphological pattern, collecting rival interpretations."""
        if len(stem) < 3:
            return None, None, []

        # Imperfect verbs are recognisable by their prefix + trilateral shape.
        if len(stem) == 4 and stem[0] in _IMPERFECT_PREFIXES:
            person = {
                "ي": "3rd person masculine",
                "ت": "2nd person / 3rd feminine",
                "ا": "1st person singular",
                "ن": "1st person plural",
            }.get(stem[0], "")
            desc = f"imperfect verb, {person}".rstrip(", ")
            return desc, PartOfSpeech.VERB, ["noun with initial " + stem[0]]

        matches: list[tuple[str, PartOfSpeech]] = []
        for pattern, desc, pos in _PATTERNS:
            if pattern.match(stem):
                matches.append((desc, pos))
                if len(matches) >= 3:
                    break
        if not matches:
            return None, None, []

        primary_desc, primary_pos = matches[0]
        alternatives = [desc for desc, _ in matches[1:]]
        return primary_desc, primary_pos, alternatives

    def _nominal_suffix(self, stem: str) -> str | None:
        for suffix, desc in _NOMINAL_SUFFIXES:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
                return desc
        return None

    def _note_vocalisation(self, result: MorphologyResult, surface: str) -> None:
        """Record whether the word was vocalised.

        Undiacritised Arabic is genuinely more ambiguous, and downstream
        consumers -- including the confidence display -- should know.
        """
        proc = self._proc
        if proc.has_tashkeel(surface):
            result.features["vocalized"] = True
        else:
            result.features["vocalized"] = False
            if result.confidence is not None:
                # Ambiguity penalty for unvocalised input.
                result.confidence = min(result.confidence, 0.8)


@register("morphology", "builtin")
def _make_builtin_arabic(**_: object) -> BuiltinArabicMorphology:
    return BuiltinArabicMorphology()


__all__ = ["BuiltinArabicMorphology"]
