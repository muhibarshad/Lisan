"""Transliteration (romanisation).

Two schemes ship by default:

``din31635``
    Scholarly Arabic romanisation (ʿilman, rabbī). One Latin character per
    Arabic letter, which makes it a clean deterministic character map --
    unlike ALA-LC, which needs full vocalisation and a lexicon. This is the
    default because it is what Arabic textbooks use.

``buckwalter``
    ASCII-only, fully reversible. Useful for debugging and interoperating with
    other Arabic NLP tools, not for learners.

Both are pure character mappings with no external dependency. Quality depends
on the input being vocalised: unvocalised Arabic cannot be romanised correctly
by *any* method without morphological analysis, so callers should prefer
diacritised text and treat the output of undiacritised input as approximate.
"""

from __future__ import annotations

import unicodedata
from typing import ClassVar

from lisan.languages.arabic import TASHKEEL_RE, TATWEEL_RE
from lisan.providers.registry import register

# -- DIN 31635 -------------------------------------------------------------
# Consonants. Long vowels and diphthongs are resolved contextually below.
_DIN_CONSONANTS: dict[str, str] = {
    "ا": "ā",
    "ب": "b",
    "ت": "t",
    "ث": "ṯ",
    "ج": "ǧ",
    "ح": "ḥ",
    "خ": "ḫ",
    "د": "d",
    "ذ": "ḏ",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "š",
    "ص": "ṣ",
    "ض": "ḍ",
    "ط": "ṭ",
    "ظ": "ẓ",
    "ع": "ʿ",
    "غ": "ġ",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "و": "w",
    "ي": "y",
    "ى": "ā",
    "ء": "ʾ",
    "أ": "ʾ",
    "إ": "ʾ",
    "آ": "ʾā",
    "ؤ": "ʾ",
    "ئ": "ʾ",
    "ة": "a",  # tāʾ marbūṭa: 'a' in pause, 'at' in construct
    "ٱ": "",  # waṣla: elided in pronunciation
    # Persian/Urdu extensions, so the same provider serves those languages.
    "پ": "p",
    "چ": "č",
    "ژ": "ž",
    "گ": "g",
    "ک": "k",
    "ی": "y",
    "ٹ": "ṭ",
    "ڈ": "ḍ",
    "ڑ": "ṛ",
    "ں": "ṅ",
    "ہ": "h",
    "ھ": "h",
    "ے": "e",
}

#: Short vowels and other diacritics.
_DIN_MARKS: dict[str, str] = {
    "َ": "a",  # fatḥa
    "ُ": "u",  # ḍamma
    "ِ": "i",  # kasra
    "ً": "an",  # fatḥatān
    "ٌ": "un",  # ḍammatān
    "ٍ": "in",  # kasratān
    "ْ": "",  # sukūn: no vowel
    "ّ": "",  # šadda: handled by doubling
    "ٰ": "ā",  # dagger alif
}

SHADDA = "ّ"
SUKUN = "ْ"
FATHA = "َ"
DAMMA = "ُ"
KASRA = "ِ"

#: Sun letters: the lām of the definite article assimilates to these.
_SUN_LETTERS = frozenset("تثدذرزسشصضطظلن")

#: Proclitic particles have fixed vowels that are normally left unwritten,
#: so they are tabulated rather than derived.
_PROCLITIC_ROMAN: dict[str, str] = {
    "و": "wa",
    "ف": "fa",
    "ب": "bi",
    "ك": "ka",
    "ل": "li",
    "س": "sa",
    "ال": "al-",
    "وال": "wa-l-",
    "فال": "fa-l-",
    "بال": "bi-l-",
    "كال": "ka-l-",
    "لل": "li-l-",
}

#: Words whose pronunciation no character rule can recover, keyed by their
#: undiacritised form. Kept deliberately tiny -- this is an escape hatch, not
#: a dictionary.
_IRREGULAR: dict[str, str] = {
    "الله": "allāh",  # dagger alif is normally unwritten
    "اللهم": "allāhumma",
    "هذا": "hāḏā",
    "هذه": "hāḏihi",
    "ذلك": "ḏālika",
    "لكن": "lākin",
    "الرحمن": "ar-raḥmān",
    "طه": "ṭāhā",
    "داود": "dāwūd",
}

# -- Buckwalter ------------------------------------------------------------
_BUCKWALTER: dict[str, str] = {
    "ا": "A", "ب": "b", "ت": "t", "ث": "v", "ج": "j", "ح": "H", "خ": "x",
    "د": "d", "ذ": "*", "ر": "r", "ز": "z", "س": "s", "ش": "$", "ص": "S",
    "ض": "D", "ط": "T", "ظ": "Z", "ع": "E", "غ": "g", "ف": "f", "ق": "q",
    "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "y",
    "ى": "Y", "ة": "p", "ء": "'", "أ": ">", "إ": "<", "آ": "|", "ؤ": "&",
    "ئ": "}", "ٱ": "{", "َ": "a", "ُ": "u", "ِ": "i", "ً": "F", "ٌ": "N",
    "ٍ": "K", "ْ": "o", "ّ": "~", "ٰ": "`", "ـ": "_",
}


class ArabicTransliterator:
    """Rule-based romanisation for Arabic-script languages."""

    name = "builtin-translit"
    languages = ("ar", "fa", "ur")

    def __init__(self, scheme: str = "din31635") -> None:
        self.scheme = scheme

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def transliterate(self, text: str, language: str = "ar") -> str:
        if self.scheme == "buckwalter":
            return self._buckwalter(text)
        return self._din(text)

    # -- Buckwalter -------------------------------------------------------

    def _buckwalter(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return "".join(_BUCKWALTER.get(ch, ch) for ch in text)

    # -- DIN 31635 --------------------------------------------------------

    def _din(self, text: str) -> str:
        """Romanise text word by word."""
        text = unicodedata.normalize("NFC", TATWEEL_RE.sub("", text))
        return " ".join(self._din_word(w) for w in text.split() if w)

    def transliterate_segments(
        self,
        proclitics: list[str],
        stem: str,
        enclitics: list[str],
        language: str = "ar",
    ) -> str:
        """Romanise a morphologically segmented word.

        Follows the usual scholarly convention: proclitic particles are
        written as separate words (``wa qul``) while pronominal suffixes stay
        attached to the stem (``zidnī``). Producing this from the segmentation
        is far more reliable than trying to infer word boundaries from the
        string alone.
        """
        if self.scheme == "buckwalter":
            return self._buckwalter("".join([*proclitics, stem, *enclitics]))

        # Prefer romanising stem+suffix as one string so vowel context is
        # preserved (زِدْ + نِي -> zidnī, not zid + ny). Fall back to the
        # suffix table only when the suffix is written without diacritics.
        joined = stem + "".join(enclitics)
        if TASHKEEL_RE.search("".join(enclitics)) or not enclitics:
            stem_text = self._din_word(joined)
        else:
            stem_text = self._din_word(stem)
            for suffix in enclitics:
                stem_text += self._enclitic(suffix) or self._din_word(suffix)

        parts = [self._proclitic(p) for p in proclitics]
        parts.append(stem_text)
        return " ".join(p for p in parts if p)

    def _proclitic(self, form: str) -> str:
        """Romanise a proclitic particle.

        Proclitics are usually written without their vowel, so the generic
        rules would yield a bare consonant (``w`` rather than ``wa``). Their
        pronunciation is fixed, so it is simply tabulated.
        """
        bare = TASHKEEL_RE.sub("", form)
        known = _PROCLITIC_ROMAN.get(bare)
        if known is not None:
            return known
        return self._din_word(form)

    #: Pronominal suffixes whose vowel is normally left unwritten. Applied
    #: only when the suffix carries no diacritics of its own.
    _ENCLITIC_ROMAN: ClassVar[dict[str, str]] = {
        "ني": "nī",
        "نا": "nā",
        "ها": "hā",
        "هم": "hum",
        "هن": "hunna",
        "كم": "kum",
        "كن": "kunna",
        "هما": "humā",
        "كما": "kumā",
        "ي": "ī",
        "ك": "ka",
        "ه": "hu",
    }

    def _enclitic(self, form: str) -> str | None:
        """Romanise a pronominal suffix, or ``None`` to fall back to rules."""
        bare = TASHKEEL_RE.sub("", form)
        return self._ENCLITIC_ROMAN.get(bare)

    def _split_clusters(self, word: str) -> list[tuple[str, set[str]]]:
        """Split into ``(base letter, marks)`` pairs.

        Diacritics legitimately appear in either order in real text -- both
        ``letter+fatḥa+šadda`` and ``letter+šadda+fatḥa`` occur -- so marks are
        collected into a set attached to their base letter rather than being
        read positionally.
        """
        clusters: list[tuple[str, set[str]]] = []
        for ch in word:
            if TASHKEEL_RE.match(ch):
                if clusters:
                    clusters[-1][1].add(ch)
                continue
            clusters.append((ch, set()))
        return clusters

    def _din_word(self, word: str) -> str:
        if not word:
            return ""
        # Non-Arabic passes through untouched, keeping mixed text readable.
        if not any("؀" <= ch <= "ۿ" for ch in word):
            return word

        word = unicodedata.normalize("NFC", TATWEEL_RE.sub("", word))

        # A few high-frequency words are irregular enough that rules cannot
        # reach them. The divine name is the clearest case: its dagger alif is
        # usually unwritten, so no rule can recover the long ā.
        bare = TASHKEEL_RE.sub("", word)
        fixed = _IRREGULAR.get(bare)
        if fixed is not None:
            return fixed

        clusters = self._split_clusters(word)
        if not clusters:
            return ""

        # The definite article is prosodic, not just orthographic: its vowel
        # elides and its lām assimilates to a following sun letter.
        prefix, clusters = self._take_article(clusters)

        out: list[str] = []
        for idx, (letter, marks) in enumerate(clusters):
            nxt = clusters[idx + 1] if idx + 1 < len(clusters) else None
            out.append(self._render_cluster(letter, marks, idx, nxt, out))

        return prefix + "".join(out)

    def _take_article(
        self, clusters: list[tuple[str, set[str]]]
    ) -> tuple[str, list[tuple[str, set[str]]]]:
        """Strip a leading definite article, returning its romanised form.

        ``الشمس`` is written *al-šams* but pronounced *aš-šams*; a learner
        needs the pronounced form.
        """
        if len(clusters) < 3:
            return "", clusters
        if clusters[0][0] not in ("ا", "ٱ") or clusters[1][0] != "ل":
            return "", clusters
        # A lām carrying its own vowel is part of the stem, not the article.
        if clusters[1][1] & {FATHA, DAMMA, KASRA}:
            return "", clusters

        rest = clusters[2:]
        sun_letter = _DIN_CONSONANTS.get(rest[0][0], "")
        if rest[0][0] in _SUN_LETTERS:
            # Assimilated: the lām is absorbed and the sun letter doubles.
            # The šadda that marks this is then redundant, so drop it.
            rest = [(rest[0][0], rest[0][1] - {SHADDA}), *rest[1:]]
            return f"a{sun_letter}-", rest
        return "al-", rest

    def _render_cluster(
        self,
        letter: str,
        marks: set[str],
        idx: int,
        nxt: tuple[str, set[str]] | None,
        out: list[str],
    ) -> str:
        """Romanise one consonant plus its diacritics."""
        prev = out[-1] if out else ""

        # -- long vowels and diphthongs, which depend on the preceding vowel
        if letter in ("ا", "ى", "ٰ") and not marks:
            if prev.endswith("a"):
                out[-1] = prev[:-1] + "ā"
                return ""
            # Word-initial alif is a hamza seat or waṣla: a short vowel.
            if idx == 0:
                return "a"
            if prev.endswith("an"):
                # Silent alif of tanwīn fatḥ: عِلْمًا -> ʿilman, no extra vowel.
                return ""
            return "ā"

        if letter == "و" and not (marks & {FATHA, DAMMA, KASRA}):
            if prev.endswith("u"):
                out[-1] = prev[:-1] + "ū"
                return ""
            if prev.endswith("a") and SUKUN in marks:
                out[-1] = prev[:-1] + "aw"
                return ""
        if letter in ("ي", "ی") and not (marks & {FATHA, DAMMA, KASRA}):
            if prev.endswith("i"):
                out[-1] = prev[:-1] + "ī"
                return ""
            if prev.endswith("a") and SUKUN in marks:
                out[-1] = prev[:-1] + "ay"
                return ""

        base = _DIN_CONSONANTS.get(letter)
        if base is None:
            return letter

        # Tāʾ marbūṭa is pronounced 'a' in pause but 't' when a case ending
        # follows: مَدْرَسَة -> madrasa, but الْمَدْرَسَةِ -> al-madrasati.
        if letter == "ة":
            if marks & {FATHA, DAMMA, KASRA, "ً", "ٌ", "ٍ"}:
                base = "t"
            else:
                # Pausal form: the preceding fatḥa already supplies the vowel.
                if prev.endswith("a"):
                    return ""
                return "a"

        # A šadda on the first letter of a word marks assimilation with the
        # *previous* word (Quranic قُل رَّبِّ). Doubling it standalone would be
        # wrong, so it is ignored at word-initial position.
        if SHADDA in marks and idx > 0 and base:
            base = base * 2

        vowel = ""
        for mark in (FATHA, DAMMA, KASRA, "ً", "ٌ", "ٍ"):
            if mark in marks:
                vowel = _DIN_MARKS[mark]
                break

        return base + vowel


@register("transliteration", "builtin")
def _make_transliterator(scheme: str = "din31635", **_: object) -> ArabicTransliterator:
    return ArabicTransliterator(scheme=scheme)


@register("transliteration", "buckwalter")
def _make_buckwalter(**_: object) -> ArabicTransliterator:
    return ArabicTransliterator(scheme="buckwalter")


__all__ = ["ArabicTransliterator"]
