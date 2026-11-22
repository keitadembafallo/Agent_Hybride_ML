"""
Unit tests for LLMClient.

External API calls are intercepted via sys.modules injection — neither the
openai nor the anthropic package needs to be installed to run these tests.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from llm.llm_client import BudgetExceededException, LLMClient, UnsupportedProviderError
from memory.event_store import EventStore
from memory.state_manager import StateManager


# ── Mock response factories ───────────────────────────────────────────────────

def _openai_resp(text: str = "openai ok", in_tok: int = 12, out_tok: int = 6) -> MagicMock:
    r = MagicMock()
    r.choices[0].message.content = text
    r.usage.prompt_tokens = in_tok
    r.usage.completion_tokens = out_tok
    return r


def _anthropic_resp(text: str = "anthropic ok", in_tok: int = 8, out_tok: int = 4) -> MagicMock:
    r = MagicMock()
    r.content[0].text = text
    r.usage.input_tokens = in_tok
    r.usage.output_tokens = out_tok
    return r


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _purge_api_modules():
    """Remove any injected API mocks from sys.modules after each test."""
    yield
    sys.modules.pop("openai", None)
    sys.modules.pop("anthropic", None)


@pytest.fixture
def openai_mock():
    """Inject a mock openai module; return the mock client instance."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _openai_resp()
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod
    return mock_client


@pytest.fixture
def anthropic_mock():
    """Inject a mock anthropic module; return the mock client instance."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _anthropic_resp()
    mock_mod = MagicMock()
    mock_mod.Anthropic.return_value = mock_client
    sys.modules["anthropic"] = mock_mod
    return mock_client


@pytest.fixture
def state(tmp_path):
    return StateManager(path=tmp_path / "state.json")


@pytest.fixture
def store(tmp_path):
    return EventStore(path=tmp_path / "events.jsonl")


@pytest.fixture
def client(state, store):
    return LLMClient(state=state, store=store, pipeline_id="pipe-t", max_llm_calls=3)


@pytest.fixture
def tight_client(state, store):
    """One call allowed, then exhausted."""
    return LLMClient(state=state, store=store, pipeline_id="pipe-tight", max_llm_calls=1)


@pytest.fixture
def empty_client(state, store):
    """Budget already at zero."""
    return LLMClient(state=state, store=store, pipeline_id="pipe-empty", max_llm_calls=0)


# ── Budget enforcement ────────────────────────────────────────────────────────

class TestBudget:
    def test_fresh_client_reports_full_budget(self, client):
        assert client.remaining_calls() == 3

    def test_zero_budget_client_reports_zero(self, empty_client):
        assert empty_client.remaining_calls() == 0

    def test_call_decrements_remaining(self, client, openai_mock):
        client.call("q", 10)
        assert client.remaining_calls() == 2

    def test_budget_exhausted_raises(self, empty_client):
        with pytest.raises(BudgetExceededException):
            empty_client.call("q", 10)

    def test_exception_names_pipeline_id(self, empty_client):
        with pytest.raises(BudgetExceededException, match="pipe-empty"):
            empty_client.call("q", 10)

    def test_no_api_call_when_budget_exceeded(self, empty_client, openai_mock):
        with pytest.raises(BudgetExceededException):
            empty_client.call("q", 10)
        openai_mock.chat.completions.create.assert_not_called()

    def test_last_call_succeeds_then_next_raises(self, tight_client, openai_mock):
        tight_client.call("first", 10)
        with pytest.raises(BudgetExceededException):
            tight_client.call("second", 10)

    def test_remaining_persists_across_client_instances(self, state, store):
        """Budget survives LLMClient re-instantiation via StateManager."""
        c1 = LLMClient(state=state, store=store, pipeline_id="pipe-p", max_llm_calls=2)
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_resp()
        mock_mod = MagicMock()
        mock_mod.OpenAI.return_value = mock_client
        sys.modules["openai"] = mock_mod
        c1.call("q", 10)

        c2 = LLMClient(state=state, store=store, pipeline_id="pipe-p", max_llm_calls=2)
        assert c2.remaining_calls() == 1

    def test_no_event_written_when_budget_exceeded(self, empty_client, store):
        with pytest.raises(BudgetExceededException):
            empty_client.call("q", 10)
        assert store.get_all() == []


# ── OpenAI backend ────────────────────────────────────────────────────────────

class TestOpenAIBackend:
    def test_default_provider_calls_openai(self, client, openai_mock):
        client.call("hello", 100)
        openai_mock.chat.completions.create.assert_called_once()

    def test_default_provider_returns_text(self, client, openai_mock):
        assert client.call("hello", 100) == "openai ok"

    def test_explicit_openai_provider(self, client, openai_mock):
        assert client.call("hello", 100, provider="openai") == "openai ok"

    def test_uses_gpt4o_model(self, client, openai_mock):
        client.call("q", 10)
        kw = openai_mock.chat.completions.create.call_args[1]
        assert kw["model"] == "gpt-4o"

    def test_passes_prompt_as_user_message(self, client, openai_mock):
        client.call("my prompt", 10)
        kw = openai_mock.chat.completions.create.call_args[1]
        assert kw["messages"][0] == {"role": "user", "content": "my prompt"}

    def test_passes_max_tokens(self, client, openai_mock):
        client.call("q", 256)
        kw = openai_mock.chat.completions.create.call_args[1]
        assert kw["max_tokens"] == 256


# ── Anthropic backend ─────────────────────────────────────────────────────────

class TestAnthropicBackend:
    def test_anthropic_provider_returns_text(self, client, anthropic_mock):
        assert client.call("hello", 100, provider="anthropic") == "anthropic ok"

    def test_uses_claude_sonnet_model(self, client, anthropic_mock):
        client.call("q", 10, provider="anthropic")
        kw = anthropic_mock.messages.create.call_args[1]
        assert kw["model"] == "claude-sonnet-4-5"

    def test_passes_prompt_as_user_message(self, client, anthropic_mock):
        client.call("my prompt", 10, provider="anthropic")
        kw = anthropic_mock.messages.create.call_args[1]
        assert kw["messages"][0] == {"role": "user", "content": "my prompt"}

    def test_passes_max_tokens(self, client, anthropic_mock):
        client.call("q", 512, provider="anthropic")
        kw = anthropic_mock.messages.create.call_args[1]
        assert kw["max_tokens"] == 512

    def test_anthropic_decrements_budget(self, client, anthropic_mock):
        client.call("q", 10, provider="anthropic")
        assert client.remaining_calls() == 2


# ── Unknown provider ──────────────────────────────────────────────────────────

class TestUnknownProvider:
    def test_raises_unsupported_provider_error(self, client):
        with pytest.raises(UnsupportedProviderError):
            client.call("q", 10, provider="gemini")

    def test_error_mentions_provider_name(self, client):
        with pytest.raises(UnsupportedProviderError, match="gemini"):
            client.call("q", 10, provider="gemini")

    def test_unknown_provider_does_not_consume_budget(self, client):
        with pytest.raises(UnsupportedProviderError):
            client.call("q", 10, provider="gemini")
        assert client.remaining_calls() == 3

    def test_unknown_provider_writes_no_event(self, client, store):
        with pytest.raises(UnsupportedProviderError):
            client.call("q", 10, provider="gemini")
        assert store.get_all() == []


# ── Event logging ─────────────────────────────────────────────────────────────

class TestEventLogging:
    @staticmethod
    def _logged(store):
        events = [event for event in store.get_all() if event.type == "llm.call_logged"]
        assert len(events) == 1
        return events[0]

    def test_call_persists_attempt_before_completed_event(self, client, store, openai_mock):
        client.call("hi", 20)
        events = store.get_all()
        assert [event.type for event in events] == ["llm.call_attempted", "llm.call_logged"]
        assert events[0].payload["prompt"] == "hi"

    def test_event_type(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).type == "llm.call_logged"

    def test_event_source(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).source == "llm"

    def test_payload_pipeline_id(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["pipeline_id"] == "pipe-t"

    def test_payload_provider(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["provider"] == "openai"

    def test_payload_prompt(self, client, store, openai_mock):
        client.call("my question", 20)
        assert self._logged(store).payload["prompt"] == "my question"

    def test_payload_response(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["response"] == "openai ok"

    def test_payload_input_tokens(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["input_tokens"] == 12

    def test_payload_output_tokens(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["output_tokens"] == 6

    def test_payload_estimated_cost_present(self, client, store, openai_mock):
        client.call("hi", 20)
        assert "estimated_cost_usd" in self._logged(store).payload

    def test_payload_cost_is_positive(self, client, store, openai_mock):
        client.call("hi", 20)
        assert self._logged(store).payload["estimated_cost_usd"] > 0.0

    def test_payload_cost_is_float(self, client, store, openai_mock):
        client.call("hi", 20)
        assert isinstance(self._logged(store).payload["estimated_cost_usd"], float)

    def test_openai_cost_calculation(self, client, store, openai_mock):
        # 12 input @ $5/M + 6 output @ $15/M = (60 + 90) / 1_000_000
        client.call("hi", 20)
        expected = round(12 * 5e-6 + 6 * 15e-6, 6)
        assert self._logged(store).payload["estimated_cost_usd"] == pytest.approx(expected)

    def test_anthropic_cost_calculation(self, client, store, anthropic_mock):
        # 8 input @ $3/M + 4 output @ $15/M
        client.call("hi", 20, provider="anthropic")
        expected = round(8 * 3e-6 + 4 * 15e-6, 6)
        assert self._logged(store).payload["estimated_cost_usd"] == pytest.approx(expected)

    def test_anthropic_event_logged(self, client, store, anthropic_mock):
        client.call("hi", 20, provider="anthropic")
        events = store.get_all()
        assert len(events) == 2
        assert self._logged(store).payload["provider"] == "anthropic"

    def test_multiple_calls_write_multiple_events(self, client, store, openai_mock):
        client.call("first", 10)
        client.call("second", 10)
        events = store.get_all()
        assert len(events) == 4
        assert [event.type for event in events].count("llm.call_attempted") == 2
        assert [event.type for event in events].count("llm.call_logged") == 2
