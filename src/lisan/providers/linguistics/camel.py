"""CAMeL Tools morphology provider -- OPT-IN ONLY.

CAMeL Tools is the strongest open Arabic morphological analyzer available, and
it is genuinely better than Lisan's built-in analyzer: full CALIMA databases,
MLE and BERT disambiguation, and multi-dialect coverage.

**It is not the default, for licensing reasons.** The CAMeL Tools *code* is
MIT, but the CALIMA morphology databases it needs (``calima-msa-r13`` and
friends) are distributed under **GPL v2**. Making that a hard dependency would
impose copyleft obligations on everyone who installs Lisan, which conflicts
with this project's Apache-2.0 licence and with the brief's "prefer permissive
licences" requirement.

So it is available to any user who actively chooses it::

    pip install 'lisan[camel]'
    camel_data -i morphology-db-msa-r13
    export LISAN_LINGUISTICS__MORPHOLOGY_PROVIDER=camel-tools

See docs/licensing.md for the full analysis.
"""

from __future__ import annotations

import logging
from typing import Any

from lisan.domain.models import PartOfSpeech
from lisan.providers.base import MorphologyResult
from lisan.providers.registry import register

logger = logging.getLogger(__name__)

#: CAMeL/CALIMA part-of-speech tags mapped onto our universal tagset.
_POS_MAP: dict[str, PartOfSpeech] = {
    "noun": PartOfSpeech.NOUN,
    "noun_prop": PartOfSpeech.PROPN,
    "noun_num": PartOfSpeech.NUM,
    "noun_quant": PartOfSpeech.NOUN,
    "adj": PartOfSpeech.ADJ,
    "adj_comp": PartOfSpeech.ADJ,
    "adj_num": PartOfSpeech.ADJ,
    "adv": PartOfSpeech.ADV,
    "adv_interrog": PartOfSpeech.ADV,
    "adv_rel": PartOfSpeech.ADV,
    "verb": PartOfSpeech.VERB,
    "verb_pseudo": PartOfSpeech.VERB,
    "pron": PartOfSpeech.PRON,
    "pron_dem": PartOfSpeech.PRON,
    "pron_exclam": PartOfSpeech.PRON,
    "pron_interrog": PartOfSpeech.PRON,
    "pron_rel": PartOfSpeech.PRON,
    "prep": PartOfSpeech.ADP,
    "conj": PartOfSpeech.CONJ,
    "conj_sub": PartOfSpeech.CONJ,
    "part": PartOfSpeech.PART,
    "part_det": PartOfSpeech.DET,
    "part_focus": PartOfSpeech.PART,
    "part_fut": PartOfSpeech.PART,
    "part_interrog": PartOfSpeech.PART,
    "part_neg": PartOfSpeech.PART,
    "part_restrict": PartOfSpeech.PART,
    "part_verb": PartOfSpeech.PART,
    "part_voc": PartOfSpeech.PART,
    "interj": PartOfSpeech.INTJ,
    "punc": PartOfSpeech.PUNCT,
    "digit": PartOfSpeech.NUM,
}

#: Readable expansions for CALIMA feature codes.
_ASPECT = {"p": "perfect", "i": "imperfect", "c": "imperative"}
_PERSON = {"1": "1st person", "2": "2nd person", "3": "3rd person"}
_GENDER = {"m": "masculine", "f": "feminine"}
_NUMBER = {"s": "singular", "d": "dual", "p": "plural"}
_STATE = {"i": "indefinite", "d": "definite", "c": "construct"}
_CASE = {"n": "nominative", "a": "accusative", "g": "genitive"}


class CamelToolsMorphology:
    """Arabic morphology backed by CAMeL Tools' CALIMA databases."""

    name = "camel-tools"
    languages = ("ar",)

    def __init__(self, database: str | None = None, **_: Any) -> None:
        self.database = database or "calima-msa-r13"
        self._disambiguator: Any = None

    def is_available(self) -> tuple[bool, str | None]:
        try:
            import camel_tools  # noqa: F401
        except ImportError:
            return False, (
                "camel-tools is not installed. Install with:\n"
                "    pip install 'lisan[camel]'\n"
                "Note: its CALIMA databases are GPL v2 licensed."
            )
        try:
            self._load()
        except Exception as exc:
            return False, str(exc)
        return True, None

    def _load(self) -> Any:
        if self._disambiguator is not None:
            return self._disambiguator

        from camel_tools.disambig.mle import MLEDisambiguator

        try:
            self._disambiguator = MLEDisambiguator.pretrained(self.database)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the CAMeL database '{self.database}'. "
                f"Download it with:\n    camel_data -i morphology-db-msa-r13\n"
                f"({exc})"
            ) from exc
        return self._disambiguator

    def analyze(self, tokens: list[str], language: str = "ar") -> list[MorphologyResult]:
        if not tokens:
            return []

        disambiguator = self._load()
        # Whole-sentence disambiguation: CAMeL uses context, which is the main
        # advantage over the built-in analyzer's word-at-a-time approach.
        disambiguated = disambiguator.disambiguate(tokens)

        results: list[MorphologyResult] = []
        # strict=True: the disambiguator returns one analysis per token.
        for token, word in zip(tokens, disambiguated, strict=True):
            results.append(self._convert(token, word))
        return results

    def _convert(self, surface: str, word: Any) -> MorphologyResult:
        result = MorphologyResult(surface=surface)
        analyses = getattr(word, "analyses", None) or []
        if not analyses:
            return result

        scored = analyses[0]
        analysis = scored.analysis if hasattr(scored, "analysis") else scored[1]

        result.lemma = self._clean(analysis.get("lex"))
        result.root = self._format_root(analysis.get("root"))
        result.normalized = self._clean(analysis.get("diac"))
        result.gloss = self._clean_gloss(analysis.get("gloss"))
        result.part_of_speech = _POS_MAP.get(
            (analysis.get("pos") or "").lower(), PartOfSpeech.UNKNOWN
        )
        result.morphology = self._describe(analysis)
        result.features = {
            "pattern": analysis.get("pattern"),
            "source": "calima",
            "database": self.database,
        }

        # More than one analysis means genuine ambiguity worth surfacing.
        if len(analyses) > 1:
            alternatives = []
            for other in analyses[1:4]:
                other_analysis = (
                    other.analysis if hasattr(other, "analysis") else other[1]
                )
                gloss = self._clean_gloss(other_analysis.get("gloss"))
                pos = other_analysis.get("pos", "")
                if gloss:
                    alternatives.append(f"{gloss} ({pos})")
            result.alternatives = alternatives
            result.confidence = 0.7
        else:
            result.confidence = 0.9

        return result

    @staticmethod
    def _clean(value: Any) -> str | None:
        if not value or not isinstance(value, str):
            return None
        # CALIMA lemmas carry a trailing sense number, e.g. "kitAb_1".
        return value.split("_")[0].strip() or None

    @staticmethod
    def _clean_gloss(value: Any) -> str | None:
        if not value or not isinstance(value, str):
            return None
        # Glosses are semicolon-separated alternatives; keep the first few.
        parts = [p.strip() for p in value.split(";") if p.strip()]
        return "/".join(parts[:3]) or None

    @staticmethod
    def _format_root(value: Any) -> str | None:
        if not value or not isinstance(value, str) or value == "NOAN":
            return None
        # CALIMA writes roots as "k.t.b"; we display them spaced.
        return " ".join(value.split("."))

    @staticmethod
    def _describe(analysis: dict[str, Any]) -> str | None:
        """Turn CALIMA feature codes into a readable description."""
        parts: list[str] = []

        aspect = _ASPECT.get((analysis.get("asp") or "").lower())
        if aspect:
            parts.append(f"{aspect} verb")

        person = _PERSON.get(str(analysis.get("per") or "").lower())
        gender = _GENDER.get((analysis.get("gen") or "").lower())
        number = _NUMBER.get((analysis.get("num") or "").lower())
        agreement = " ".join(p for p in (person, gender, number) if p)
        if agreement:
            parts.append(agreement)

        state = _STATE.get((analysis.get("stt") or "").lower())
        if state:
            parts.append(state)
        case = _CASE.get((analysis.get("cas") or "").lower())
        if case:
            parts.append(case)

        return ", ".join(parts) or None


@register("morphology", "camel-tools")
def _make_camel(database: str | None = None, **kwargs: Any) -> CamelToolsMorphology:
    return CamelToolsMorphology(database=database, **kwargs)


__all__ = ["CamelToolsMorphology"]
