from __future__ import annotations

import json
from typing import TYPE_CHECKING

from bus.event_bus import Event
from memory.event_store import EventStore

if TYPE_CHECKING:
    from bus.event_bus import EventBus

_EVENT_REJECTED = "llm.suggestions_rejected"


class InvalidLLMResponseException(Exception):
    """Raised when the LLM response cannot be parsed into a list of suggestions."""


class ResponseValidator:
    """
    Validates LLM suggestion responses against an authorised catalog.

    Accepted suggestions (present in catalog) are returned.
    Rejected suggestions (missing from catalog or non-string) are logged
    as a single 'llm.suggestions_rejected' event in the EventStore.
    """

    def __init__(
        self, store: EventStore, pipeline_id: str, bus: EventBus | None = None
    ) -> None:
        self._store = store
        self._pipeline_id = pipeline_id
        self._bus = bus

    # ── Public API ────────────────────────────────────────────────────────────

    def validate_llm_suggestions(
        self, response: str, catalog: list[str]
    ) -> list[str]:
        """
        Parse *response* as JSON, filter against *catalog*, log rejections.

        Expected JSON shapes:
          - bare list  : ["suggestion_a", "suggestion_b"]
          - wrapped obj: {"suggestions": ["suggestion_a", "suggestion_b"]}

        Raises InvalidLLMResponseException for any other structure.
        """
        items = self._parse(response)
        catalog_set = set(catalog)

        accepted: list[str] = []
        rejected: list[str] = []

        for item in items:
            if not isinstance(item, str):
                rejected.append(repr(item))
            elif item in catalog_set:
                accepted.append(item)
            else:
                rejected.append(item)

        if rejected:
            self._log_rejected(rejected)

        return accepted

    # ── JSON parsing ──────────────────────────────────────────────────────────

    def _parse(self, response: str) -> list:
        # A provider may return a non-string payload (e.g. ``None`` when the
        # message has no text content). Treat it as an invalid LLM response so
        # planner.enhance applies the same graceful W1 fallback instead of
        # leaking an AttributeError outside its try/except.
        if not isinstance(response, str):
            raise InvalidLLMResponseException(
                f"LLM response must be a string, got {type(response).__name__}."
            )
        text = response.strip()
        if not text:
            raise InvalidLLMResponseException("LLM response is empty.")

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidLLMResponseException(
                f"LLM response is not valid JSON: {exc}"
            ) from exc

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            if "suggestions" not in data:
                raise InvalidLLMResponseException(
                    "LLM response is a JSON object but has no 'suggestions' key. "
                    "Expected a JSON array or {'suggestions': [...]}."
                )
            inner = data["suggestions"]
            if not isinstance(inner, list):
                raise InvalidLLMResponseException(
                    f"'suggestions' key must map to a JSON array, "
                    f"got {type(inner).__name__}."
                )
            return inner

        raise InvalidLLMResponseException(
            f"LLM response must be a JSON array or an object with a "
            f"'suggestions' key, got {type(data).__name__}."
        )

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log_rejected(self, rejected: list[str]) -> None:
        event = Event(
            type=_EVENT_REJECTED,
            source="response_validator",
            payload={
                "pipeline_id": self._pipeline_id,
                "rejected": rejected,
                "reason": "not_in_catalog",
            },
        )
        if self._bus is not None:
            self._bus.publish(event)
        else:
            self._store.append(event)
