"""Generic fallback processor.

Used when no dedicated processor exists for the detected language. It keeps
the pipeline running end to end -- transcription, segmentation, LLM
translation and context all still work -- just without language-specific
morphology. That is the intended graceful degradation for a new language.
"""

from __future__ import annotations

from lisan.domain.models import Script
from lisan.languages.base import BaseLanguageProcessor, register_language


@register_language
class GenericProcessor(BaseLanguageProcessor):
    """Fallback for unrecognised languages."""

    code = "und"
    name = "Unknown"
    script = Script.OTHER
    needs_transliteration = False


def _latin(code: str, name: str) -> type[BaseLanguageProcessor]:
    """Create and register a processor for a Latin-script language."""

    cls = type(
        f"{name}Processor",
        (BaseLanguageProcessor,),
        {
            "code": code,
            "name": name,
            "script": Script.LATIN,
            "needs_transliteration": False,
            "__doc__": f"Processor for {name}.",
        },
    )
    return register_language(cls)


# Latin-script languages need no script handling beyond the defaults, so they
# are generated rather than written out. Languages with real script-specific
# behaviour get their own module (see arabic.py, persian.py, urdu.py).
EnglishProcessor = _latin("en", "English")
FrenchProcessor = _latin("fr", "French")
SpanishProcessor = _latin("es", "Spanish")
GermanProcessor = _latin("de", "German")
ItalianProcessor = _latin("it", "Italian")
PortugueseProcessor = _latin("pt", "Portuguese")
IndonesianProcessor = _latin("id", "Indonesian")
MalayProcessor = _latin("ms", "Malay")


@register_language
class TurkishProcessor(BaseLanguageProcessor):
    """Turkish.

    Latin script, but dotted/dotless i means the default ``.lower()`` used for
    comparison keys is wrong, so casing is handled explicitly.
    """

    code = "tr"
    name = "Turkish"
    script = Script.LATIN
    needs_transliteration = False

    def _timing_key(self, text: str) -> str:
        text = text.replace("I", "ı").replace("İ", "i")
        return "".join(ch for ch in self.normalize(text).lower() if ch.isalnum())


__all__ = ["GenericProcessor", "TurkishProcessor"]
