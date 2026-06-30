from __future__ import annotations

from bus.event_bus import Event
from memory.event_store import EventStore

_SEP = "═" * 66
_THIN = "─" * 66

# Event types that unconditionally indicate a failure.
_FAIL_TYPES = frozenset({"evaluator.validation_failed", "executor.job_failed"})

# Markers embedded in the output string — used by tests to locate sections.
MARKER_FAIL = "<< FAIL >>"
MARKER_LAST_BEFORE_FAIL = "[*** LAST BEFORE FAIL ***]"
MARKER_NO_FAIL = "no failures"
MARKER_FAIL_DETECTED = "FAIL detected"
MARKER_PROMPT_START = "--- PROMPT ---"
MARKER_PROMPT_END = "--- END PROMPT ---"
MARKER_RESPONSE_START = "--- RESPONSE ---"
MARKER_RESPONSE_END = "--- END RESPONSE ---"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_fail(event: Event) -> bool:
    if event.type in _FAIL_TYPES:
        return True
    if event.type == "evaluator.eval_done":
        return event.payload.get("status") == "FAIL"
    return False


def _payload_summary(event: Event) -> str:
    """One-line human-readable summary of the most relevant payload fields."""
    t = event.type
    p = event.payload

    if t == "planner.plan_created":
        steps = p.get("steps", [])
        c = p.get("constraints", {})
        return (
            f"template={p.get('template')}, steps={len(steps)}, "
            f"max_llm_calls={c.get('max_llm_calls')}, "
            f"min_auc={c.get('min_auc_threshold')}"
        )
    if t == "evaluator.validation_passed":
        return "passed=True"
    if t == "evaluator.validation_failed":
        errors = p.get("errors", [])
        preview = errors[:2]
        return f"passed=False, errors={len(errors)}: {preview}"
    if t == "evaluator.eval_done":
        return (
            f"status={p.get('status')}, "
            f"auc={float(p.get('auc', 0)):.4f}, "
            f"f1={float(p.get('f1', 0)):.4f}, "
            f"threshold={float(p.get('threshold', 0)):.4f}"
        )
    if t == "executor.job_started":
        return "pipeline starting…"
    if t == "executor.job_completed":
        models = list((p.get("models") or {}).keys())
        return f"best_model={p.get('best_model')}, models={models}"
    if t == "executor.job_failed":
        err = (p.get("error") or "")[:120]
        return f"error={err}"
    if t == "llm.call_logged":
        cost = float(p.get("estimated_cost_usd", 0))
        return (
            f"provider={p.get('provider')}, "
            f"in={p.get('input_tokens')} tok, "
            f"out={p.get('output_tokens')} tok, "
            f"cost=${cost:.6f}"
        )
    if t == "llm.suggestions_rejected":
        return f"rejected={p.get('rejected')}"
    if t == "planner.llm_call_requested":
        return (
            f"auc={float(p.get('auc', 0)):.4f}, "
            f"threshold={float(p.get('threshold', 0)):.4f}, "
            f"remaining_calls={p.get('remaining_calls')}"
        )
    if t == "planner.llm_suggestions_validated":
        return f"suggestions={p.get('suggestions')}"
    # Generic fallback: first 4 non-pipeline_id fields
    items = [(k, v) for k, v in p.items() if k != "pipeline_id"][:4]
    return ", ".join(f"{k}={v}" for k, v in items)


def _llm_block(label: str, text: str, start_marker: str, end_marker: str) -> list[str]:
    bar = _THIN
    lines = [f"  {start_marker}", f"  {bar}"]
    for line in text.splitlines():
        lines.append(f"  | {line}")
    lines.append(f"  {bar}")
    lines.append(f"  {end_marker}")
    return lines


# ── Public API ────────────────────────────────────────────────────────────────

def replay_pipeline(pipeline_id: str, store: EventStore) -> str:
    """
    Reconstruct and format all events for *pipeline_id* in chronological order.

    Returns a multi-line string containing:
    - Header with pipeline ID, event count, and FAIL/pass status.
    - One block per event: ISO timestamp, source, event type, payload summary.
    - For 'llm.call_logged': the full prompt and response verbatim.
    - The event immediately before the first FAIL is annotated with
      MARKER_LAST_BEFORE_FAIL; the FAIL event itself with MARKER_FAIL.
    """
    events = sorted(store.replay(pipeline_id), key=lambda e: e.timestamp)

    if not events:
        return f"No events found for pipeline '{pipeline_id}'.\n"

    # Locate first FAIL event.
    fail_idx: int | None = None
    for i, ev in enumerate(events):
        if _is_fail(ev):
            fail_idx = i
            break

    pre_fail_idx: int | None = (
        fail_idx - 1 if fail_idx is not None and fail_idx > 0 else None
    )

    out: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    status_label = (
        MARKER_FAIL_DETECTED if fail_idx is not None else MARKER_NO_FAIL
    )
    out.append(_SEP)
    out.append(f"  Pipeline Replay — {pipeline_id}")
    out.append(f"  {len(events)} event(s)  |  {status_label}")
    out.append(_SEP)
    out.append("")

    # ── Event blocks ──────────────────────────────────────────────────────────
    for i, event in enumerate(events):
        is_fail_ev = _is_fail(event)
        is_pre_fail = (i == pre_fail_idx)

        ts = event.timestamp.isoformat()
        tags: list[str] = []
        if is_pre_fail:
            tags.append(MARKER_LAST_BEFORE_FAIL)
        if is_fail_ev:
            tags.append(MARKER_FAIL)
        tag_str = "  " + "  ".join(tags) if tags else ""

        out.append(f"[{ts}]  {event.source}  |  {event.type}{tag_str}")
        out.append(f"  {_payload_summary(event)}")

        # For LLM calls: show the full prompt and response verbatim.
        if event.type == "llm.call_logged":
            prompt = event.payload.get("prompt", "")
            response = event.payload.get("response", "")
            out.extend(_llm_block(
                "prompt", prompt,
                MARKER_PROMPT_START, MARKER_PROMPT_END,
            ))
            out.extend(_llm_block(
                "response", response,
                MARKER_RESPONSE_START, MARKER_RESPONSE_END,
            ))

        out.append("")

    out.append(_SEP)
    return "\n".join(out)
