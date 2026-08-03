"""llama.cpp provider.

``llama-server`` speaks the OpenAI protocol, so the OpenAI-compatible client
already covers it -- this module exists so ``LISAN_LLM__PROVIDER=llamacpp``
works as users expect, and as the place to add llama.cpp-specific behaviour
(native GBNF grammars, slot management) if it is ever needed.

Registration happens in :mod:`lisan.providers.llm.openai_compat`.
"""

from __future__ import annotations

from lisan.providers.llm.openai_compat import OpenAICompatibleProvider

__all__ = ["OpenAICompatibleProvider"]
