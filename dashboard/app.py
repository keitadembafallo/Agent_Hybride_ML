"""IGNIS / PEEM — Dashboard de trace (lecture seule).

Consommateur strictement passif de la trace : ce module n'exécute AUCUN pipeline
et n'importe AUCUN module cœur (planner / executor / evaluator / memory / bus).
Il lit uniquement les fichiers déjà produits :

  - events.jsonl : un événement JSON par ligne (append-only), clé métier
                   ``payload.pipeline_id`` ;
  - state.json   : dict ``{pipeline_id: rapport_final}``.

Jointure events <-> state : exclusivement par ``pipeline_id``. On scanne la
racine récursivement, on agrège toutes les lignes de tous les events.jsonl puis
on regroupe par id, et on fusionne tous les state.json en une seule table.
L'emplacement (runs/act1, runs/act2, ...) n'a donc aucune importance.

Lancement :  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════
# Couche I/O — pure, sans Streamlit, testable isolément.
# ═══════════════════════════════════════════════════════════════════════════


def find_files(root: Path, filename: str) -> list[Path]:
    """Retourne tous les fichiers ``filename`` sous ``root`` (récursif, trié)."""
    if not root.exists() or not root.is_dir():
        return []
    return sorted(root.rglob(filename))


def load_events(root: Path) -> list[dict[str, Any]]:
    """Agrège tous les events.jsonl sous ``root`` en une liste plate.

    Chaque ligne est parsée en JSON ; les lignes vides ou malformées sont
    ignorées proprement (jamais d'exception remontée). Chaque événement est
    annoté de ``_source_file`` pour la traçabilité.
    """
    events: list[dict[str, Any]] = []
    for path in find_files(root, "events.jsonl"):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict) and isinstance(obj.get("payload"), dict):
                obj.setdefault("_source_file", str(path))
                events.append(obj)
    return events


def load_states(root: Path) -> dict[str, dict[str, Any]]:
    """Fusionne tous les state.json sous ``root`` en ``{pipeline_id: state}``.

    Les fichiers absents, illisibles ou malformés sont ignorés. En cas de
    collision d'id entre deux fichiers, le dernier rencontré l'emporte.
    """
    states: dict[str, dict[str, Any]] = {}
    for path in find_files(root, "state.json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        for pid, report in obj.items():
            if isinstance(report, dict):
                states[pid] = report
    return states


def group_by_pipeline(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Regroupe par ``payload.pipeline_id``, triés chronologiquement."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        pid = ev.get("payload", {}).get("pipeline_id")
        if pid is None:
            continue
        grouped.setdefault(pid, []).append(ev)
    for pid in grouped:
        grouped[pid].sort(key=lambda e: e.get("timestamp", ""))
    return grouped


# ═══════════════════════════════════════════════════════════════════════════
# Couche extraction — helpers sur les événements d'un seul pipeline.
# ═══════════════════════════════════════════════════════════════════════════


def _all(events: list[dict[str, Any]], etype: str) -> list[dict[str, Any]]:
    return [e for e in events if e.get("type") == etype]


def _first(events: list[dict[str, Any]], etype: str) -> dict[str, Any] | None:
    for e in events:
        if e.get("type") == etype:
            return e
    return None


def _last(events: list[dict[str, Any]], etype: str) -> dict[str, Any] | None:
    found = _all(events, etype)
    return found[-1] if found else None


def _fmt_auc(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"


# Decision-metric label read from payload["metric"]: "AUC" by default (every
# classification event), "R²" for a regression run whose "auc" fields carry R².
_METRIC_LABELS = {"r2": "R²"}


def _metric_label(payload: dict[str, Any] | None) -> str:
    return _METRIC_LABELS.get(str((payload or {}).get("metric") or "auc"), "AUC")


def _view_metric_label(view: "PipelineView") -> str:
    return _metric_label(view.plan)


# ═══════════════════════════════════════════════════════════════════════════
# Vue agrégée d'un pipeline.
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PipelineView:
    pipeline_id: str
    events: list[dict[str, Any]]
    state: dict[str, Any] = field(default_factory=dict)

    final_status: str = "inconnu"
    final_auc: float | None = None
    best_model: str | None = None
    threshold: float | None = None
    llm_calls: int = 0

    plan: dict[str, Any] | None = None
    auc_trajectory: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    llm_logged: list[dict[str, Any]] = field(default_factory=list)
    validated: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    drift_events: list[dict[str, Any]] = field(default_factory=list)
    drift_halts: list[dict[str, Any]] = field(default_factory=list)


def build_pipeline_view(
    pipeline_id: str,
    events: list[dict[str, Any]],
    state: dict[str, Any] | None,
) -> PipelineView:
    """Construit la vue agrégée à partir des événements + state (optionnel)."""
    state = state or {}
    view = PipelineView(pipeline_id=pipeline_id, events=events, state=state)

    # Plan exécuté + seuil.
    plan_ev = _first(events, "planner.plan_created")
    if plan_ev is not None:
        view.plan = plan_ev.get("payload", {})
        constraints = view.plan.get("constraints", {}) or {}
        view.threshold = constraints.get("min_auc_threshold")

    # Trajectoire AUC : un point par eval_done, dans l'ordre chronologique.
    for i, ev in enumerate(_all(events, "evaluator.eval_done"), start=1):
        p = ev.get("payload", {})
        view.auc_trajectory.append(
            {
                "étape": i,
                "auc": p.get("auc"),
                "status": p.get("status"),
                "timestamp": ev.get("timestamp"),
            }
        )

    # Corrections, appels LLM, validations, rejets.
    view.suggestions = [e.get("payload", {}) for e in _all(events, "planner.suggestion_applied")]
    view.llm_logged = [e.get("payload", {}) for e in _all(events, "llm.call_logged")]
    view.validated = [e.get("payload", {}) for e in _all(events, "planner.llm_suggestions_validated")]
    view.rejected = [e.get("payload", {}) for e in _all(events, "llm.suggestions_rejected")]
    view.drift_events = [e.get("payload", {}) for e in _all(events, "evaluator.drift_detected")]
    view.drift_halts = [e.get("payload", {}) for e in _all(events, "evaluator.drift_halt")]

    # --- Synthèse d'état, avec fallbacks events <-> state ---
    last_eval = _last(events, "evaluator.eval_done")
    if last_eval is not None:
        ep = last_eval.get("payload", {})
        view.final_status = ep.get("status") or view.final_status
        view.final_auc = ep.get("auc")
        if view.threshold is None:
            view.threshold = ep.get("threshold")

    last_job = _last(events, "executor.job_completed")
    if last_job is not None:
        view.best_model = last_job.get("payload", {}).get("best_model")

    # Appels LLM : préférer le state (llm_calls_made), sinon compter les events.
    if "llm_calls_made" in state:
        view.llm_calls = state.get("llm_calls_made") or 0
    else:
        view.llm_calls = len(view.llm_logged)

    # Compléments depuis le state si l'event correspondant manque.
    if view.final_auc is None:
        view.final_auc = state.get("auc")
    if view.best_model is None:
        view.best_model = state.get("best_model")
    if view.threshold is None:
        view.threshold = state.get("threshold")
    if view.final_status == "inconnu":
        view.final_status = state.get("eval_status") or state.get("status") or "inconnu"

    return view


def short_label(view: PipelineView) -> str:
    """Libellé court pour le sélecteur de la sidebar."""
    return (
        f"{view.final_status} · {_view_metric_label(view)} {_fmt_auc(view.final_auc)} · "
        f"LLM {view.llm_calls} · {view.pipeline_id[:8]}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Couche UI Streamlit.
# ═══════════════════════════════════════════════════════════════════════════

_STATUS_STYLE: dict[str, str] = {
    "PASS": "background:#2e7d32;color:white",
    "completed": "background:#2e7d32;color:white",
    "FAIL": "background:#c62828;color:white",
    "inconnu": "background:#37474f;color:white",
}


def _status_badge(status: str) -> None:
    style = _STATUS_STYLE.get(status, _STATUS_STYLE["inconnu"])
    st.markdown(
        f'<span style="{style};padding:4px 14px;border-radius:4px;'
        f'font-weight:bold;font-size:0.9rem">{status}</span>',
        unsafe_allow_html=True,
    )


def _payload_summary(ev: dict[str, Any]) -> str:
    """Résumé lisible et court du payload pour la timeline."""
    etype = ev.get("type", "")
    p = ev.get("payload", {})
    if etype == "planner.plan_created":
        c = p.get("constraints", {}) or {}
        return (
            f"template={p.get('template')} · steps={len(p.get('steps', []))} · "
            f"max_llm={c.get('max_llm_calls')} · seuil={c.get('min_auc_threshold')}"
        )
    if etype == "evaluator.validation_passed":
        return f"passed={p.get('passed')} · errors={len(p.get('errors', []))}"
    if etype == "evaluator.validation_failed":
        return f"errors={p.get('errors')}"
    if etype == "executor.job_started":
        return "démarrage…"
    if etype == "executor.job_completed":
        return f"best={p.get('best_model')} · models={list((p.get('models') or {}).keys())}"
    if etype == "executor.job_failed":
        return f"error={str(p.get('error', ''))[:100]}"
    if etype == "evaluator.eval_done":
        return f"{p.get('status')} · {_metric_label(p)}={_fmt_auc(p.get('auc'))} · seuil={p.get('threshold')}"
    if etype == "planner.llm_call_requested":
        return f"{_metric_label(p)}={_fmt_auc(p.get('auc'))} · remaining_calls={p.get('remaining_calls')}"
    if etype == "llm.call_logged":
        return f"{p.get('provider')} · cost=${p.get('estimated_cost_usd')} · resp={p.get('response')}"
    if etype == "llm.suggestions_rejected":
        return f"rejected={p.get('rejected')} · reason={p.get('reason')}"
    if etype == "planner.llm_suggestions_validated":
        return f"suggestions={p.get('suggestions')}"
    if etype == "evaluator.drift_detected":
        return f"features={p.get('features')} · max {p.get('max_feature')} PSI={p.get('max_psi')}"
    if etype == "evaluator.drift_halt":
        return f"ARRÊT PRÉVENTIF · features={p.get('features')} · max PSI={p.get('max_psi')}"
    if etype == "planner.suggestion_applied":
        return (
            f"applied={p.get('applied_now')} · "
            f"{p.get('auc_before')}→{p.get('auc_after')} (Δ{p.get('delta_auc')}) · "
            f"passed={p.get('passed')}"
        )
    if etype == "planner.suggestions_reverted":
        return (
            f"ANNULÉES={p.get('reverted')} · {p.get('score_before')}→{p.get('score_after')} "
            f"< meilleur {p.get('best_score')} · retenues={p.get('applied_cumulative')}"
        )
    rest ={k: v for k, v in p.items() if k != "pipeline_id"}
    return json.dumps(rest, ensure_ascii=False)[:120]


def render_detail(view: PipelineView) -> None:
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.subheader(f"Pipeline `{view.pipeline_id}`")
    with col_badge:
        st.write("")
        _status_badge(view.final_status)

    # En-tête d'état via st.metric.
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Statut final", view.final_status)
    if isinstance(view.final_auc, (int, float)) and isinstance(view.threshold, (int, float)):
        c2.metric(f"{_view_metric_label(view)} finale", _fmt_auc(view.final_auc), f"{view.final_auc - view.threshold:+.4f} vs seuil")
    else:
        c2.metric(f"{_view_metric_label(view)} finale", _fmt_auc(view.final_auc))
    c3.metric("Best model", view.best_model or "—")
    c4.metric("Seuil", f"{view.threshold:.2f}" if isinstance(view.threshold, (int, float)) else "—")
    c5.metric("Appels LLM", view.llm_calls)

    if not view.state:
        st.warning("Aucun state.json associé à ce pipeline_id (présent uniquement dans la trace).")
    elif not view.events:
        st.warning("Aucun événement pour ce pipeline_id (présent uniquement dans le state).")

    st.divider()

    # Plan exécuté.
    st.markdown("### Plan exécuté")
    if view.plan:
        pc1, pc2 = st.columns([1, 1])
        with pc1:
            st.write(f"**Template :** `{view.plan.get('template', '—')}`")
            st.write(f"**Objectif :** {view.plan.get('objective', '—')}")
            st.write("**Steps :**")
            st.write(view.plan.get("steps", []))
        with pc2:
            st.write("**Constraints :**")
            st.json(view.plan.get("constraints", {}))
    else:
        st.caption("Pas de planner.plan_created dans la trace.")

    # Trajectoire AUC.
    label = _view_metric_label(view)
    st.markdown("### Trajectoire de l'AUC" if label == "AUC" else f"### Trajectoire du {label}")
    if view.auc_trajectory:
        df_auc = pd.DataFrame(view.auc_trajectory)
        chart_df = df_auc.set_index("étape")[["auc"]].dropna()
        if not chart_df.empty:
            st.line_chart(chart_df)
        st.dataframe(df_auc, use_container_width=True, hide_index=True)
        if view.threshold is not None:
            st.caption(f"Seuil de réussite : {view.threshold}")
    else:
        st.caption(f"Aucun evaluator.eval_done : pas de trajectoire {_view_metric_label(view)}.")

    # Corrections appliquées.
    st.markdown("### Corrections appliquées")
    if view.suggestions:
        rows = [
            {
                "applied_now": s.get("applied_now"),
                "applied_cumulative": s.get("applied_cumulative"),
                "auc_before": s.get("auc_before"),
                "auc_after": s.get("auc_after"),
                "delta_auc": s.get("delta_auc"),
                "passed": s.get("passed"),
            }
            for s in view.suggestions
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Aucune correction appliquée (chemin déterministe pur).")

    # Appels LLM.
    st.markdown("### Appels LLM")
    if view.llm_logged:
        for i, call in enumerate(view.llm_logged, start=1):
            validated = view.validated[i - 1].get("suggestions", []) if i - 1 < len(view.validated) else []
            rejected = view.rejected[i - 1].get("rejected", []) if i - 1 < len(view.rejected) else []
            header = (
                f"Appel #{i} — {call.get('provider', '?')} — "
                f"in={call.get('input_tokens')} / out={call.get('output_tokens')} tok — "
                f"${call.get('estimated_cost_usd')}"
            )
            with st.expander(header, expanded=(i == 1)):
                tab_p, tab_r, tab_s = st.tabs(["Prompt", "Réponse", "Suggestions"])
                with tab_p:
                    st.code(call.get("prompt", ""), language=None)
                with tab_r:
                    st.code(call.get("response", ""), language=None)
                with tab_s:
                    ca, cr = st.columns(2)
                    with ca:
                        st.write("**Retenues**")
                        for s in validated or []:
                            st.write(f"- {s}")
                        if not validated:
                            st.caption("(aucune)")
                    with cr:
                        st.write("**Rejetées**")
                        for s in rejected or []:
                            st.write(f"- {s}")
                        if not rejected:
                            st.caption("(aucune)")
    else:
        st.caption("Aucun appel LLM (0 appel — décision purement déterministe).")

    if view.rejected:
        rows = [{"rejected": r.get("rejected"), "reason": r.get("reason")} for r in view.rejected]
        st.markdown("**Rejets (détail) :**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Dérive (affichée UNIQUEMENT si un événement de dérive est présent).
    if view.drift_events or view.drift_halts:
        st.markdown("### Dérive (PSI)")
        if view.drift_halts:
            halt = view.drift_halts[-1]
            st.error(
                f"🛡️ Arrêt préventif sur dérive sévère — features "
                f"{halt.get('features')}, max PSI {halt.get('max_psi')} "
                f"≥ halt {halt.get('halt_threshold')}. "
                "Garde-fou déclenché (succès, pas une panne) : pipeline suspendu "
                "avant entraînement."
            )
        for drift in view.drift_events:
            thr = drift.get("threshold")
            st.warning(
                f"⚠️ Dérive détectée — feature(s) {drift.get('features')}, "
                f"max {drift.get('max_feature')} PSI {drift.get('max_psi')} "
                f"> seuil {thr}"
            )
            psi = drift.get("psi") or {}
            if psi:
                rows = [{"feature": f, "PSI": v, "seuil": thr, "dérive": v >= (thr or 0.2)}
                        for f, v in psi.items()]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Timeline complète.
    st.markdown("### Timeline complète")
    timeline = [
        {
            "timestamp": ev.get("timestamp"),
            "source": ev.get("source"),
            "type": ev.get("type"),
            "résumé": _payload_summary(ev),
        }
        for ev in view.events
    ]
    if timeline:
        st.dataframe(pd.DataFrame(timeline), use_container_width=True, hide_index=True)
    else:
        st.caption("Aucun événement.")


def main() -> None:
    st.set_page_config(page_title="PEEM — Dashboard trace", layout="wide")
    st.title("PEEM — Dashboard de trace (lecture seule)")

    # --- Sidebar : source + rafraîchissement ---
    st.sidebar.header("Source")
    root_str = st.sidebar.text_input("Répertoire racine", value=str(Path.cwd()))
    root = Path(root_str).expanduser()

    if st.sidebar.button("🔄 Rafraîchir", use_container_width=True):
        st.rerun()

    auto = st.sidebar.checkbox("Auto-refresh", value=False)
    interval = st.sidebar.number_input(
        "Intervalle (s)", min_value=1, max_value=300, value=5, disabled=not auto
    )
    if auto:
        # Rechargement périodique 100 % natif (meta refresh HTML), sans dépendance.
        # events.jsonl étant append-only, recharger relit simplement le fichier.
        st.markdown(
            f'<meta http-equiv="refresh" content="{int(interval)}">',
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Rechargement automatique toutes les {int(interval)} s.")

    # --- Chargement ---
    if not root.exists():
        st.error(f"Répertoire introuvable : `{root}`")
        return

    events = load_events(root)
    states = load_states(root)
    grouped = group_by_pipeline(events)

    if not grouped and not states:
        st.warning("Aucun events.jsonl exploitable ni state.json trouvé sous ce répertoire.")
        return

    # Union des pipelines vus côté events ET côté state.
    all_pids = sorted(set(grouped) | set(states))
    views = {
        pid: build_pipeline_view(pid, grouped.get(pid, []), states.get(pid))
        for pid in all_pids
    }

    st.sidebar.header("Pipelines")
    st.sidebar.caption(f"{len(all_pids)} pipeline(s) · {len(events)} événement(s)")
    selected = st.sidebar.selectbox(
        "Sélection",
        options=all_pids,
        format_func=lambda pid: short_label(views[pid]),
        label_visibility="collapsed",
    )

    if selected is None:
        st.info("Sélectionnez un pipeline dans la barre latérale.")
        return

    render_detail(views[selected])


if __name__ == "__main__":
    main()
