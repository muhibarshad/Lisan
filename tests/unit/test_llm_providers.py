"""LLM provider behaviour, especially failure handling.

These use a stub transport rather than a live server, so they assert on the
*policy* -- what is retried, what is not, and what the user is told -- which
is the part that has to be right when a model server misbehaves.
"""

from __future__ import annotations

import httpx
import pytest

from lisan.errors import LLMUnavailableError, ModelNotFoundError, ProviderError
from lisan.providers.base import LLMMessage
from lisan.providers.llm.ollama import OllamaProvider

MESSAGES = [LLMMessage(role="user", content="hello")]


class _Recorder:
    """Counts calls and raises or returns whatever the test dictates."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, payload: dict) -> object:
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _provider(**kwargs) -> OllamaProvider:
    return OllamaProvider(timeout=1.0, **kwargs)


class TestFailurePolicy:
    def test_connect_error_is_not_retried(self, monkeypatch):
        """Nothing is listening. Retrying only delays the real message."""
        recorder = _Recorder(httpx.ConnectError("refused"))
        provider = _provider(max_retries=3)
        monkeypatch.setattr(provider, "_request", recorder)

        with pytest.raises(LLMUnavailableError) as caught:
            provider.complete(MESSAGES)

        assert recorder.calls == 1
        assert "ollama serve" in (caught.value.remedy or "")

    def test_connect_error_is_not_swallowed_by_network_error(self, monkeypatch):
        """ConnectError subclasses NetworkError; ordering must respect that.

        Catching NetworkError first would misreport a dead server as an
        unresponsive one, and send the user chasing the wrong problem.
        """
        assert issubclass(httpx.ConnectError, httpx.NetworkError)

        provider = _provider(max_retries=2)
        monkeypatch.setattr(
            provider, "_request", _Recorder(httpx.ConnectError("refused"))
        )
        with pytest.raises(LLMUnavailableError):
            provider.complete(MESSAGES)

    def test_timeout_is_retried_exactly_once(self, monkeypatch):
        """A cold model can be slow once. A warm one that is slow stays slow."""
        recorder = _Recorder(httpx.ReadTimeout("too slow"))
        provider = _provider(max_retries=5)
        monkeypatch.setattr(provider, "_request", recorder)

        with pytest.raises(ProviderError):
            provider.complete(MESSAGES)

        # Not six attempts: the user would wait six timeouts to learn nothing.
        assert recorder.calls == 2

    def test_timeout_then_success(self, monkeypatch):
        from lisan.providers.base import LLMResponse

        ok = LLMResponse(text="{}", model="stub")
        recorder = _Recorder(httpx.ReadTimeout("cold start"), ok)
        provider = _provider(max_retries=2)
        monkeypatch.setattr(provider, "_request", recorder)

        assert provider.complete(MESSAGES).text == "{}"
        assert recorder.calls == 2

    def test_timeout_message_names_the_limit_and_offers_a_way_out(self, monkeypatch):
        provider = OllamaProvider(timeout=42.0, max_retries=0)
        monkeypatch.setattr(provider, "_request", _Recorder(httpx.ReadTimeout("x")))

        with pytest.raises(ProviderError) as caught:
            provider.complete(MESSAGES)

        assert "42s" in caught.value.message
        remedy = caught.value.remedy or ""
        assert "LISAN_LLM__TIMEOUT" in remedy
        assert "--no-llm" in remedy

    def test_transport_errors_use_the_full_retry_budget(self, monkeypatch):
        """Unlike a timeout, a transient transport blip may clear on its own."""
        recorder = _Recorder(httpx.ReadError("blip"))
        provider = _provider(max_retries=2)
        monkeypatch.setattr(provider, "_request", recorder)
        monkeypatch.setattr("time.sleep", lambda _s: None)

        with pytest.raises(ProviderError):
            provider.complete(MESSAGES)

        assert recorder.calls == 3


class TestRequestShape:
    def test_schema_becomes_the_format_field(self):
        """Grammar-constrained decoding, not prompt-and-hope."""
        captured: dict = {}
        provider = _provider()
        provider._request = lambda payload: captured.update(payload)  # type: ignore[assignment]

        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        try:
            provider.complete(MESSAGES, schema=schema)
        except Exception:
            pass

        assert captured["format"] == schema
        assert captured["stream"] is False

    def test_http_404_names_the_missing_model(self):
        provider = _provider(model="ghost:7b")
        transport = httpx.MockTransport(lambda _r: httpx.Response(404, text="no"))
        original = httpx.Client

        class _Patched(original):  # type: ignore[misc, valid-type]
            def __init__(self, **kwargs):
                kwargs["transport"] = transport
                super().__init__(**kwargs)

        httpx.Client = _Patched  # type: ignore[misc]
        try:
            with pytest.raises(ModelNotFoundError) as caught:
                provider.complete(MESSAGES)
        finally:
            httpx.Client = original  # type: ignore[misc]

        assert "ghost:7b" in (caught.value.remedy or caught.value.message)


class TestNullProvider:
    def test_null_provider_is_always_available(self):
        from lisan.providers.llm.null import NullLLMProvider

        assert NullLLMProvider().is_available() == (True, None)

    def test_structured_calls_get_parseable_emptiness(self):
        """An empty object parses cleanly and yields no fields.

        Downstream stages then fill in nothing, rather than crashing on
        unparseable output or -- far worse for a learner -- receiving a
        plausible invented gloss.
        """
        import json

        from lisan.providers.llm.null import NullLLMProvider

        response = NullLLMProvider().complete(MESSAGES, schema={"type": "object"})
        assert json.loads(response.text) == {}

    def test_free_text_calls_return_nothing_at_all(self):
        from lisan.providers.llm.null import NullLLMProvider

        assert NullLLMProvider().complete(MESSAGES).text == ""
