"""
IGNIS Pipeline Monitor — Streamlit dashboard.

Run:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memory.event_store import EventStore  # noqa: E402
from memory.replay import replay_pipeline  # noqa: E402

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IGNIS — Pipeline Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)

_DEFAULT_STORE = _ROOT / "events.jsonl"

# ── Status helpers ────────────────────────────────────────────────────────────

_STATUS_STYLE: dict[str, str] = {
    "PASS":    "background:#2e7d32;color:white",
    "FAIL":    "background:#c62828;color:white",
    "RUNNING": "background:#e65100;color:white",
    "PENDING": "background:#546e7a;color:white",
    "UNKNOWN": "background:#37474f;color:white",
}

_STEP_STATUS_LABELS: dict[str, str] = {
    "done":    "done",
    "failed":  "failed",
    "running": "running",
    "pending": "pending",
}


def _badge(text: str, style: str) -> None:
    st.markdown(
        f'<span style="{style};padding:4px 14px;border-radius:4px;'
        f'font-weight:bold;font-size:0.9rem">{text}</span>',
        unsafe_allow_html=True,
    )


def _status_badge(status: str) -> None:
    style = _STATUS_STYLE.get(status, _STATUS_STYLE["UNKNOWN"])
    _badge(status, style)


# ── Derivation helpers ────────────────────────────────────────────────────────

def _derive_status(events: list) -> str:
    eval_done = next((e for e in events if e.type == "evaluator.eval_done"), None)
    if eval_done:
        return eval_done.payload.get("status", "UNKNOWN")
    if any(e.type in {"executor.job_failed", "evaluator.validation_failed"} for e in events):
        return "FAIL"
    if any(e.type == "executor.job_started" for e in events):
        if not any(e.type == "executor.job_completed" for e in events):
            return "RUNNING"
    if any(e.type == "planner.plan_created" for e in events):
        return "PENDING"
    return "UNKNOWN"


def _get_pipeline_ids(store: EventStore) -> list[str]:
    seen: list[str] = []
    for e in store.get_all():
        pid = e.payload.get("pipeline_id")
        if pid and pid not in seen:
            seen.append(pid)
    return seen


def _get_plan_info(events: list) -> dict | None:
    ev = next((e for e in events if e.type == "planner.plan_created"), None)
    if not ev:
        return None
    return {
        "template": ev.payload.get("template"),
        "steps": ev.payload.get("steps", []),
        "constraints": ev.payload.get("constraints", {}),
    }


def _get_step_rows(events: list, steps: list[str]) -> list[dict]:
    has_completed = any(e.type == "executor.job_completed" for e in events)
    has_failed = any(e.type == "executor.job_failed" for e in events)
    has_started = any(e.type == "executor.job_started" for e in events)
    has_eval = any(e.type == "evaluator.eval_done" for e in events)

    if has_eval or has_completed:
        raw = "done"
    elif has_failed:
        raw = "failed"
    elif has_started:
        raw = "running"
    else:
        raw = "pending"

    label = _STEP_STATUS_LABELS[raw]
    return [{"Step": s, "Status": label} for s in steps]


def _get_metrics(events: list) -> dict | None:
    ev = next((e for e in events if e.type == "evaluator.eval_done"), None)
    if not ev:
        return None
    p = ev.payload
    return {
        "auc":       float(p.get("auc", 0)),
        "f1":        float(p.get("f1", 0)),
        "threshold": float(p.get("threshold", 0)),
    }


def _get_llm_decisions(events: list) -> list[dict]:
    llm_calls       = [e for e in events if e.type == "llm.call_logged"]
    validated_evs   = [e for e in events if e.type == "planner.llm_suggestions_validated"]
    rejected_evs    = [e for e in events if e.type == "llm.suggestions_rejected"]

    decisions = []
    for i, call in enumerate(llm_calls):
        p   = call.payload
        val = validated_evs[i] if i < len(validated_evs) else None
        rej = rejected_evs[i]  if i < len(rejected_evs)  else None
        decisions.append({
            "call_index":           i + 1,
            "provider":             p.get("provider", "?"),
            "input_tokens":         p.get("input_tokens", 0),
            "output_tokens":        p.get("output_tokens", 0),
            "cost_usd":             float(p.get("estimated_cost_usd", 0)),
            "prompt":               p.get("prompt", ""),
            "response":             p.get("response", ""),
            "suggestions_accepted": val.payload.get("suggestions", []) if val else [],
            "suggestions_rejected": rej.payload.get("rejected", [])    if rej else [],
        })
    return decisions


def _event_summary(event) -> str:
    t = event.type
    p = event.payload
    if t == "planner.plan_created":
        c = p.get("constraints", {})
        return (
            f"template={p.get('template')}, "
            f"{len(p.get('steps', []))} steps, "
            f"max_llm={c.get('max_llm_calls')}"
        )
    if t == "evaluator.validation_passed":
        return "passed"
    if t == "evaluator.validation_failed":
        errs = p.get("errors", [])
        return f"{len(errs)} error(s): {errs[:1]}"
    if t == "evaluator.eval_done":
        return (
            f"status={p.get('status')}, "
            f"auc={float(p.get('auc', 0)):.4f}, "
            f"f1={float(p.get('f1', 0)):.4f}"
        )
    if t == "executor.job_started":
        return "starting…"
    if t == "executor.job_completed":
        return f"best_model={p.get('best_model')}"
    if t == "executor.job_failed":
        return f"error: {str(p.get('error', ''))[:100]}"
    if t == "llm.call_logged":
        cost = float(p.get("estimated_cost_usd", 0))
        return (
            f"provider={p.get('provider')}, "
            f"in={p.get('input_tokens')} tok, "
            f"out={p.get('output_tokens')} tok, "
            f"cost=${cost:.6f}"
        )
    if t == "planner.llm_call_requested":
        return (
            f"auc={float(p.get('auc', 0)):.4f} < "
            f"threshold={float(p.get('threshold', 0)):.4f}, "
            f"remaining={p.get('remaining_calls')}"
        )
    if t == "planner.llm_suggestions_validated":
        return f"suggestions={p.get('suggestions', [])}"
    if t == "llm.suggestions_rejected":
        return f"rejected={p.get('rejected', [])}"
    items = [(k, v) for k, v in p.items() if k != "pipeline_id"][:3]
    return ", ".join(f"{k}={v}" for k, v in items)


def _build_timeline(events: list) -> pd.DataFrame:
    rows = []
    for e in sorted(events, key=lambda x: x.timestamp):
        rows.append({
            "Timestamp":  e.timestamp.strftime("%H:%M:%S.%f")[:-3],
            "Source":     e.source,
            "Event Type": e.type,
            "Summary":    _event_summary(e),
        })
    return pd.DataFrame(rows)


# ── Main app ──────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("IGNIS — Pipeline Monitor")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Store")
        store_path_str = st.text_input(
            "events.jsonl path",
            value=str(_DEFAULT_STORE),
        )
        store_path = Path(store_path_str)

        if st.button("Refresh", use_container_width=True):
            st.rerun()

        st.divider()

        if not store_path.exists():
            st.warning(f"File not found:\n`{store_path.name}`")
            st.info("Run `python main.py` first to generate events.")
            st.stop()

        store = EventStore(path=store_path)
        pipeline_ids = _get_pipeline_ids(store)

        if not pipeline_ids:
            st.info("No pipelines in the event store yet.")
            st.stop()

        st.header("Pipelines")
        st.caption(f"{len(pipeline_ids)} pipeline(s) found")
        selected_id = st.selectbox(
            "Select a pipeline",
            options=pipeline_ids,
            format_func=lambda x: x[:8] + "…",
            label_visibility="collapsed",
        )

    # ── Load events for the selected pipeline ─────────────────────────────────
    store  = EventStore(path=store_path)
    events = sorted(store.replay(selected_id), key=lambda e: e.timestamp)

    # ── Header row: ID + status badge ─────────────────────────────────────────
    status = _derive_status(events)
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.subheader(f"Pipeline  `{selected_id}`")
    with col_badge:
        st.write("")          # vertical alignment
        _status_badge(status)

    st.divider()

    # ── Plan + Metrics (side by side) ─────────────────────────────────────────
    col_plan, col_metrics = st.columns([3, 2])

    with col_plan:
        st.subheader("Plan")
        plan_info = _get_plan_info(events)
        if plan_info:
            c = plan_info["constraints"]
            st.caption(
                f"Template: **{plan_info['template']}** — "
                f"max_llm_calls: `{c.get('max_llm_calls')}` — "
                f"min_auc_threshold: `{c.get('min_auc_threshold')}`"
            )
            step_rows = _get_step_rows(events, plan_info["steps"])
            st.dataframe(
                pd.DataFrame(step_rows),
                use_container_width=True,
                hide_index=True,
                height=min(38 * len(step_rows) + 38, 300),
            )
        else:
            st.info("No plan recorded for this pipeline.")

    with col_metrics:
        st.subheader("Final Metrics")
        metrics = _get_metrics(events)
        if metrics:
            delta = metrics["auc"] - metrics["threshold"]
            m1, m2 = st.columns(2)
            m1.metric(
                "AUC",
                f"{metrics['auc']:.4f}",
                f"{delta:+.4f} vs threshold",
                delta_color="normal",
            )
            m2.metric("F1 Score", f"{metrics['f1']:.4f}")
            st.caption(f"Min AUC threshold: `{metrics['threshold']:.4f}`")
        else:
            st.info("No evaluation result yet.")

    st.divider()

    # ── Event Timeline ────────────────────────────────────────────────────────
    st.subheader("Event Timeline")
    if events:
        st.dataframe(
            _build_timeline(events),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No events recorded for this pipeline.")

    # ── LLM Decisions ─────────────────────────────────────────────────────────
    llm_decisions = _get_llm_decisions(events)
    if llm_decisions:
        st.divider()
        st.subheader("LLM Decisions")
        for d in llm_decisions:
            header = (
                f"Call #{d['call_index']}  —  {d['provider']}  —  "
                f"in={d['input_tokens']} / out={d['output_tokens']} tok  —  "
                f"${d['cost_usd']:.6f}"
            )
            with st.expander(header, expanded=True):
                tab_prompt, tab_response, tab_suggestions = st.tabs(
                    ["Prompt", "Response", "Suggestions"]
                )

                with tab_prompt:
                    st.code(d["prompt"], language=None)

                with tab_response:
                    st.code(d["response"], language=None)

                with tab_suggestions:
                    col_acc, col_rej = st.columns(2)
                    with col_acc:
                        st.write("**Retained**")
                        if d["suggestions_accepted"]:
                            for s in d["suggestions_accepted"]:
                                st.write(f"- {s}")
                        else:
                            st.caption("(none)")
                    with col_rej:
                        st.write("**Rejected** *(not in catalog)*")
                        if d["suggestions_rejected"]:
                            for s in d["suggestions_rejected"]:
                                st.write(f"- {s}")
                        else:
                            st.caption("(none)")

    # ── Replay ────────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Replay")

    if st.button("Rejouer", type="primary"):
        output = replay_pipeline(selected_id, store)
        st.session_state["replay_output"]     = output
        st.session_state["replay_pipeline_id"] = selected_id

    # Show replay output only when it belongs to the currently selected pipeline.
    if (
        st.session_state.get("replay_pipeline_id") == selected_id
        and "replay_output" in st.session_state
    ):
        st.code(st.session_state["replay_output"], language=None)


if __name__ == "__main__":
    main()
