"""Arabic language processor.

Handles the script-level concerns that make Arabic different from a
space-delimited Latin language:

* **Diacritics (tashkeel)** are meaning-bearing and must survive to the
  reader, but interfere with lookup. We keep the original and strip only in
  the normalised copy.
* **Orthographic variation** -- أ إ آ ٱ all appear for alif, ة/ه and ى/ي
  alternate freely -- is folded for matching but never in displayed text.
* **Tatweel** (ـــ) is decorative padding with no linguistic content.
* **Arabic punctuation** (، ؛ ؟) differs from ASCII and must drive sentence
  splitting.
* **Clitics** attach directly to the stem, so whitespace tokenisation alone
  under-segments; :meth:`segment_clitics` splits them for glossing.

Everything here is deterministic string processing. Morphological analysis
proper lives in :mod:`lisan.providers.linguistics.arabic_builtin`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from lisan.domain.models import Script
from lisan.languages.base import BaseLanguageProcessor, register_language

# -- Character classes -----------------------------------------------------

#: Combining marks: fathatan..sukun, plus superscript alef and Quranic marks.
TASHKEEL = "ًٌٍَُِّْٰٕٓٔ"
#: Decorative kashida. Carries no meaning.
TATWEEL = "ـ"
#: Quranic annotation marks (sajdah, waqf signs, etc.).
QURANIC_MARKS = "ۣۖۗۘۙۚۛۜ۟۠ۢۥۦ۪ۭۨ۫۬"

TASHKEEL_RE = re.compile(f"[{TASHKEEL}]")
TATWEEL_RE = re.compile(f"[{TATWEEL}]")
QURANIC_RE = re.compile(f"[{QURANIC_MARKS}]")
DIACRITICS_RE = re.compile(f"[{TASHKEEL}{TATWEEL}{QURANIC_MARKS}]")

#: Arabic-script letters, including Persian/Urdu extensions so mixed text and
#: sibling languages tokenise correctly.
ARABIC_LETTERS = (
    "ء-غف-ي"  # core Arabic
    "ٱ-ۓ"  # extended: pe, che, gaf, Urdu letters
    "ۺ-ۿ"
)
ARABIC_WORD_RE = re.compile(f"[{ARABIC_LETTERS}{TASHKEEL}{TATWEEL}]+")
#: Words in any script, so mixed Arabic/English lines keep their Latin words.
MIXED_WORD_RE = re.compile(
    f"[{ARABIC_LETTERS}{TASHKEEL}{TATWEEL}]+"
    r"|[A-Za-z]+(?:['’-][A-Za-z]+)*"
    r"|[٠-٩]+"  # Arabic-Indic digits
    r"|\d+"
)

#: Sentence-final punctuation, Arabic and ASCII.
ARABIC_TERMINATORS = ".!?…؟۔"
#: Mid-sentence punctuation.
ARABIC_SEPARATORS = "،؛,;:"

#: Orthographic folding applied only to the normalised copy.
_NORMALIZE_MAP = {
    "آ": "ا",  # آ -> ا
    "أ": "ا",  # أ -> ا
    "إ": "ا",  # إ -> ا
    "ٱ": "ا",  # ٱ -> ا
    "ى": "ي",  # ى -> ي
    "ة": "ه",  # ة -> ه
    "ؤ": "و",  # hamza on waw -> waw
    "ئ": "ي",  # hamza on yeh -> yeh
    "ی": "ي",  # Persian yeh -> Arabic yeh
    "ک": "ك",  # Persian kaf -> Arabic kaf
}
_NORMALIZE_TABLE = str.maketrans(_NORMALIZE_MAP)

#: Arabic-Indic and extended Arabic-Indic digits -> ASCII.
_DIGIT_TABLE = str.maketrans(
    {chr(0x0660 + i): str(i) for i in range(10)}
    | {chr(0x06F0 + i): str(i) for i in range(10)}
)

# -- Clitics ---------------------------------------------------------------
# Ordered longest-first so multi-character affixes match before their
# prefixes. Each entry is (form, gloss).

PROCLITICS: tuple[tuple[str, str], ...] = (
    ("وال", "and the"),  # وال
    ("فال", "so the"),  # فال
    ("بال", "with the"),  # بال
    ("كال", "like the"),  # كال
    ("لل", "for the"),  # لل
    ("ال", "the"),  # ال
    ("و", "and"),  # و
    ("ف", "so/then"),  # ف
    ("ب", "with/by"),  # ب
    ("ك", "like/as"),  # ك
    ("ل", "for/to"),  # ل
    ("س", "will"),  # س (future marker)
)

ENCLITICS: tuple[tuple[str, str], ...] = (
    ("كما", "your (dual)"),  # كما
    ("هما", "their (dual)"),  # هما
    ("ني", "me"),  # ني -- must precede ي so زدني splits as زد + ني
    ("نا", "us/our"),  # نا
    ("كم", "your (pl.)"),  # كم
    ("كن", "your (f. pl.)"),  # كن
    ("هم", "their (m.)"),  # هم
    ("هن", "their (f.)"),  # هن
    ("ها", "her/its"),  # ها
    ("ك", "your (sing.)"),  # ك
    ("ه", "his/its"),  # ه
    ("ي", "my"),  # ي
)

#: A bare stem this long is assumed real without corroboration -- the length
#: of a standard Arabic triliteral root.
MIN_BARE_STEM = 3
#: Shorter stems are accepted only when a lexicon attests them. Two letters is
#: the floor: hollow/assimilated imperatives such as قُل and زِد.
MIN_ATTESTED_STEM = 2

#: Words that must never be clitic-stripped: they *are* these letters.
CLITIC_SAFE_WORDS = frozenset(
    {
        "الله",  # الله
        "اللهم",  # اللهم
        "لا",  # لا
        "ما",  # ما
        "من",  # من
        "في",  # في
        "على",  # على
        "إلى",  # إلى
        "هذا",  # هذا
        "هذه",  # هذه
        "واو",  # واو
        "لكن",  # لكن
        "لم",  # لم
        "لن",  # لن
        "كل",  # كل
        "بل",  # بل
        "له",  # له
        "به",  # به
        "لي",  # لي
        "بي",  # بي
        "هو",  # هو
        "هي",  # هي
    }
)


@register_language
class ArabicProcessor(BaseLanguageProcessor):
    """Processor for Arabic in all its varieties (MSA, Classical, dialectal)."""

    code = "ar"
    name = "Arabic"
    script = Script.ARABIC
    sentence_terminators = ARABIC_TERMINATORS
    needs_transliteration = True

    _word_re = MIXED_WORD_RE

    # -- normalisation ----------------------------------------------------

    def normalize(self, text: str) -> str:
        """Full normalisation for analysis: NFC, strip marks, fold letters.

        Lossy by design. The caller keeps the original for display; this form
        exists only so that ``الْكِتَاب`` and ``الكتاب`` compare equal.
        """
        text = unicodedata.normalize("NFC", text)
        text = DIACRITICS_RE.sub("", text)
        text = text.translate(_NORMALIZE_TABLE)
        text = text.translate(_DIGIT_TABLE)
        return self.collapse_whitespace(text)

    def normalize_light(self, text: str) -> str:
        """Whitespace/NFC cleanup only -- keeps diacritics.

        Used for the text shown to the learner, where tashkeel is precisely
        what they need to see.
        """
        text = unicodedata.normalize("NFC", text)
        text = TATWEEL_RE.sub("", text)
        return self.collapse_whitespace(text)

    def normalize_word(self, word: str) -> str:
        return self.normalize(word)

    @staticmethod
    def strip_tashkeel(text: str) -> str:
        """Remove vowel marks, leaving letters and other punctuation intact."""
        return TASHKEEL_RE.sub("", text)

    @staticmethod
    def has_tashkeel(text: str) -> bool:
        return bool(TASHKEEL_RE.search(text))

    @staticmethod
    def tashkeel_ratio(text: str) -> float:
        """Fraction of letters carrying a diacritic.

        Distinguishes fully-vocalised Quranic text from bare newspaper Arabic,
        which changes how much the analyzer can infer.
        """
        letters = [c for c in text if "ء" <= c <= "ي"]
        if not letters:
            return 0.0
        return len(TASHKEEL_RE.findall(text)) / len(letters)

    # -- script detection --------------------------------------------------

    @staticmethod
    def arabic_ratio(text: str) -> float:
        """Fraction of alphabetic characters written in Arabic script."""
        alpha = [c for c in text if c.isalpha()]
        if not alpha:
            return 0.0
        arabic = sum(1 for c in alpha if "؀" <= c <= "ۿ")
        return arabic / len(alpha)

    def is_arabic_token(self, token: str) -> bool:
        return bool(ARABIC_WORD_RE.fullmatch(token))

    # -- tokenisation ------------------------------------------------------

    def tokenize(self, text: str) -> list[str]:
        """Whitespace/punctuation tokenisation preserving diacritics.

        Clitics stay attached here; :meth:`segment_clitics` splits them when a
        word is analyzed, so the displayed surface form still matches the
        transcript.
        """
        text = unicodedata.normalize("NFC", text)
        return [m.group(0) for m in MIXED_WORD_RE.finditer(text)]

    def segment_clitics(
        self, word: str, known: Callable[[str], bool] | None = None
    ) -> tuple[list[str], str, list[str]]:
        """Split a word into ``(proclitics, stem, enclitics)``.

        Conservative on purpose: a wrong split yields a nonsense gloss, which
        is worse for a learner than no split at all.

        Two independent signals authorise a split:

        1. The remaining stem is at least :data:`MIN_BARE_STEM` letters, the
           length of a normal Arabic triliteral stem.
        2. ``known(stem)`` is true -- a lexicon confirms the remainder is a
           real word. This is what lets ``وَقُل`` split into ``وَ`` + ``قُل``
           (2 letters) while leaving ``وَزَن`` intact, since ``زن`` is not a
           word.

        Passing ``known`` is strongly recommended; without it only rule 1
        applies and short imperatives stay unsplit.

        Diacritics are preserved on the returned pieces.
        """
        bare = self.strip_tashkeel(word)
        normalized = self.normalize(word)
        if (
            bare in CLITIC_SAFE_WORDS
            or normalized in CLITIC_SAFE_WORDS
            or len(bare) <= 2
        ):
            return [], word, []

        # A word the lexicon already knows as a whole is never split: كتاب is
        # "book", not كـ + تاب. Whole-word evidence outranks any affix rule.
        if known is not None and known(normalized):
            return [], word, []

        def attested(candidate: str) -> bool:
            """Whether the lexicon knows this form, with or without a suffix.

            Checking the suffix-stripped core too means وبيتنا can be split
            on the strength of بيت alone, without بيتنا needing its own entry.
            """
            if known is None:
                return False
            if known(candidate):
                return True
            return any(
                candidate.endswith(suffix)
                and len(candidate) - len(suffix) >= MIN_ATTESTED_STEM
                and known(candidate[: -len(suffix)])
                for suffix, _ in ENCLITICS
            )

        def acceptable(remainder: str) -> bool:
            if len(remainder) >= MIN_BARE_STEM:
                return True
            # Allow a short remainder only when a lexicon vouches for it.
            return len(remainder) >= MIN_ATTESTED_STEM and attested(remainder)

        proclitics: list[str] = []
        enclitics: list[str] = []
        # Track the split on the bare form, then map back onto the vocalised
        # word so the learner sees real, diacritised text.
        start, end = 0, len(bare)

        for form, _gloss in PROCLITICS:
            candidate = bare[start:end]
            if not candidate.startswith(form):
                continue
            remainder = candidate[len(form) :]
            if not acceptable(remainder):
                continue
            # A single-letter proclitic is only real if what follows can stand
            # alone. Requiring the remainder to be attested stops بَيْتُهُ
            # ("his house") being read as بِـ + يته.
            if len(form) == 1 and not attested(remainder):
                continue
            proclitics.append(form)
            start += len(form)
            break  # At most one proclitic cluster; entries already merge pairs.

        # After removing a proclitic the remainder may itself be a protected
        # word: وَاللّٰه is و + الله, and الله must not lose its final ه.
        remainder = bare[start:end]
        if remainder in CLITIC_SAFE_WORDS:
            enclitic_allowed = False
        else:
            enclitic_allowed = True

        if enclitic_allowed:
            for form, _gloss in ENCLITICS:
                candidate = bare[start:end]
                if candidate.endswith(form) and acceptable(candidate[: -len(form)]):
                    enclitics.append(form)
                    end -= len(form)
                    break

        if not proclitics and not enclitics:
            return [], word, []

        stem_bare = bare[start:end]
        stem = self._map_to_vocalized(word, start, len(bare) - end) or stem_bare
        return proclitics, stem, enclitics

    def _map_to_vocalized(self, word: str, skip_start: int, skip_end: int) -> str:
        """Slice the vocalised ``word`` by *letter* counts, keeping diacritics.

        ``skip_start``/``skip_end`` are counts of consonants to drop from each
        end, measured on the undiacritised form.
        """
        letters_seen = 0
        begin = 0
        for i, ch in enumerate(word):
            if letters_seen >= skip_start:
                begin = i
                break
            if not TASHKEEL_RE.match(ch):
                letters_seen += 1
        else:
            return ""

        letters_seen = 0
        finish = len(word)
        for i in range(len(word) - 1, -1, -1):
            if letters_seen >= skip_end:
                finish = i + 1
                break
            if not TASHKEEL_RE.match(word[i]):
                letters_seen += 1
        else:
            return ""

        # Leading combining marks would be orphaned; drop them.
        result = word[begin:finish]
        while result and TASHKEEL_RE.match(result[0]):
            result = result[1:]
        return result

    # -- segmentation ------------------------------------------------------

    def split_sentences(self, text: str) -> list[str]:
        """Split on Arabic and ASCII sentence terminators."""
        if not text.strip():
            return []
        pattern = f"(?<=[{re.escape(ARABIC_TERMINATORS)}])\\s+"
        parts = re.split(pattern, text.strip())
        return [p.strip() for p in parts if p.strip()]

    def split_clauses(self, text: str) -> list[str]:
        pattern = f"\\s*[{re.escape(ARABIC_SEPARATORS)}]\\s*"
        parts = re.split(pattern, text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _timing_key(self, text: str) -> str:
        """Match ASR words ignoring diacritics and orthographic variation.

        Whisper's word timings are frequently undiacritised even when the
        segment text is not, so a naive comparison would never align.
        """
        return self.normalize(text).replace(" ", "")

    def describe(self) -> dict[str, object]:
        info = super().describe()
        info["varieties"] = ["msa", "classical", "egyptian", "levantine", "gulf"]
        return info


__all__ = [
    "ARABIC_SEPARATORS",
    "ARABIC_TERMINATORS",
    "ENCLITICS",
    "PROCLITICS",
    "TASHKEEL",
    "ArabicProcessor",
]
