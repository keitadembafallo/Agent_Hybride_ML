from __future__ import annotations

import os

from bus.event_bus import Event
from memory.event_store import EventStore
from memory.state_manager import StateManager

_EVENT_LLM_CALL = "llm.call_logged"
_OPENAI_MODEL = "gpt-4o"
_ANTHROPIC_MODEL = "claude-sonnet-4-5"

# USD per token for each provider (input / output)
_COST_TABLE: dict[str, dict[str, float]] = {
    "openai":    {"input": 5.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "anthropic": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
}

_SUPPORTED_PROVIDERS = set(_COST_TABLE)


class BudgetExceededException(Exception):
    """Raised when the LLM call budget for a pipeline is exhausted."""


class UnsupportedProviderError(ValueError):
    """Raised when an unknown provider is requested."""


class LLMClient:
    """
    Provider-agnostic LLM caller.

    Enforces a per-pipeline call budget (read from StateManager) and logs
    every call as a 'llm.call_logged' event in the EventStore before returning.
    """

    def __init__(
        self,
        state: StateManager,
        store: EventStore,
        pipeline_id: str,
        max_llm_calls: int,
    ) -> None:
        self._state = state
        self._store = store
        self._pipeline_id = pipeline_id
        self._max_llm_calls = max_llm_calls
        self._init_budget()

    # ── Budget ────────────────────────────────────────────────────────────────

    def _init_budget(self) -> None:
        current = self._state.get_pipeline_state(self._pipeline_id) or {}
        if "llm_calls_made" not in current:
            current["llm_calls_made"] = 0
            self._state.set_pipeline_state(self._pipeline_id, current)

    def remaining_calls(self) -> int:
        state = self._state.get_pipeline_state(self._pipeline_id) or {}
        return self._max_llm_calls - state.get("llm_calls_made", 0)

    def _consume_one(self) -> None:
        state = self._state.get_pipeline_state(self._pipeline_id) or {}
        state["llm_calls_made"] = state.get("llm_calls_made", 0) + 1
        self._state.set_pipeline_state(self._pipeline_id, state)

    # ── Public API ────────────────────────────────────────────────────────────

    def call(self, prompt: str, max_tokens: int, provider: str = "openai") -> str:
        if self.remaining_calls() <= 0:
            raise BudgetExceededException(
                f"LLM budget exhausted for pipeline '{self._pipeline_id}': "
                f"all {self._max_llm_calls} call(s) have been used."
            )

        if provider not in _SUPPORTED_PROVIDERS:
            raise UnsupportedProviderError(
                f"Unknown provider '{provider}'. "
                f"Supported: {sorted(_SUPPORTED_PROVIDERS)}"
            )

        if provider == "openai":
            text, in_tok, out_tok = self._call_openai(prompt, max_tokens)
        else:
            text, in_tok, out_tok = self._call_anthropic(prompt, max_tokens)

        self._consume_one()
        self._log(provider, prompt, text, in_tok, out_tok)
        return text

    # ── Provider backends ─────────────────────────────────────────────────────

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        import openai  # lazy — keeps llm/ out of sys.modules on deterministic path
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
        resp = client.chat.completions.create(
            model=_OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        return (
            resp.choices[0].message.content,
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        )

    def _call_anthropic(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        import anthropic  # lazy import
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        msg = client.messages.create(
            model=_ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return (
            msg.content[0].text,
            msg.usage.input_tokens,
            msg.usage.output_tokens,
        )

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log(
        self,
        provider: str,
        prompt: str,
        response: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        rates = _COST_TABLE[provider]
        cost = round(
            input_tokens * rates["input"] + output_tokens * rates["output"], 6
        )
        self._store.append(Event(
            type=_EVENT_LLM_CALL,
            source="llm",
            payload={
                "pipeline_id": self._pipeline_id,
                "provider": provider,
                "prompt": prompt,
                "response": response,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": cost,
            },
        ))
