"""Replay en lecture seule de la trace d'un pipeline.

``replay_pipeline(pipeline_id, source)`` reconstruit la séquence chronologique
des décisions d'un pipeline et produit DEUX sorties :

  - un objet structuré ``ReplayResult`` (retour de fonction, pour les tests) ;
  - un affichage texte lisible (``ReplayResult.text``, pour un diagnostic humain).

Le replay ne ré-exécute AUCUN pipeline et ne modifie aucun module cœur : il lit
uniquement la trace déjà produite.

Sémantique de la défaillance — on distingue nettement :

  - **défaillance technique** = ``executor.job_failed`` (exception capturée) ou
    ``evaluator.validation_failed`` : c'est LE « point de défaillance », affiché
    en clair avec l'étape concernée et la cause ;
  - **statut métier final** = ``status`` du dernier ``evaluator.eval_done``
    (PASS / FAIL) : ce n'est PAS une défaillance technique. Un pipeline corrigé
    (FAIL puis PASS, comme l'acte 2) n'a donc aucune défaillance technique.

``source`` accepte indifféremment :
  - un répertoire (str | Path) scanné récursivement pour ses ``events.jsonl`` ;
  - un ``EventStore`` (objet exposant ``.replay(pipeline_id)``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_SEP = "═" * 70
_THIN = "─" * 70

# Types d'événements qui constituent une défaillance TECHNIQUE.
_TECH_FAIL_EXECUTION = "executor.job_failed"
_TECH_FAIL_VALIDATION = "evaluator.validation_failed"
_TECH_FAIL_TYPES = frozenset({_TECH_FAIL_EXECUTION, _TECH_FAIL_VALIDATION})

# Marqueurs intégrés à la sortie texte — utilisés par les tests pour localiser
# les sections.
MARKER_FAILURE_POINT = "POINT DE DÉFAILLANCE"
MARKER_NO_TECH_FAIL = "aucune défaillance technique"
MARKER_DRIFT = "DÉRIVE"
MARKER_PREVENTIVE_HALT = "ARRÊT PRÉVENTIF SUR DÉRIVE"
MARKER_PROMPT_START = "--- CONTEXTE LLM (prompt) ---"
MARKER_PROMPT_END = "--- FIN PROMPT ---"
MARKER_RESPONSE_START = "--- RÉPONSE LLM ---"
MARKER_RESPONSE_END = "--- FIN RÉPONSE ---"


# ═══════════════════════════════════════════════════════════════════════════
# Modèle structuré
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ReplayEvent:
    timestamp: str
    source: str
    type: str
    summary: str
    payload: dict[str, Any]


@dataclass
class FailurePoint:
    """Le point de défaillance technique identifié dans la trace."""

    kind: str                 # "execution" | "validation"
    step: str | None          # id de l'étape fautive (ex. "clean")
    action: str | None        # action de l'étape (ex. "impute_and_encode")
    error_type: str | None    # ex. "SklearnAdapterError"
    cause: str                # cause lisible, condensée
    error: str                # message d'erreur brut complet
    event_index: int          # position dans la séquence chronologique


@dataclass
class DriftInfo:
    """Dérive des données détectée (PSI), informationnelle — pas une panne."""

    features: list[str]
    psi: dict[str, float]
    threshold: float
    max_feature: str | None = None
    max_psi: float | None = None


@dataclass
class ReplayResult:
    pipeline_id: str
    events: list[ReplayEvent] = field(default_factory=list)

    has_technical_failure: bool = False
    failure: FailurePoint | None = None

    # Dérive : catégorie SÉPARÉE des défaillances techniques.
    drift: DriftInfo | None = None
    preventive_halt: bool = False          # arrêt préventif garde-fou (succès)
    halt_info: dict[str, Any] | None = None

    final_business_status: str = "UNKNOWN"   # PASS | FAIL | UNKNOWN
    final_auc: float | None = None
    threshold: float | None = None
    best_model: str | None = None
    # Decision metric of final_auc: None = AUC (classification), "r2" = R².
    final_metric: str | None = None

    llm_calls: list[dict[str, Any]] = field(default_factory=list)

    text: str = ""

    def __str__(self) -> str:  # pragma: no cover - confort d'affichage
        return self.text


# ═══════════════════════════════════════════════════════════════════════════
# Chargement de la trace (dossier OU EventStore)
# ═══════════════════════════════════════════════════════════════════════════


def _coerce_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _load_from_directory(root: Path, pipeline_id: str) -> list[dict[str, Any]]:
    """Scanne récursivement ``root`` pour ses events.jsonl et filtre par id."""
    events: list[dict[str, Any]] = []
    if not root.exists() or not root.is_dir():
        return events
    for path in sorted(root.rglob("events.jsonl")):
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
            payload = obj.get("payload") if isinstance(obj, dict) else None
            if isinstance(payload, dict) and payload.get("pipeline_id") == pipeline_id:
                events.append(obj)
    return events


def _load_from_store(store: Any, pipeline_id: str) -> list[dict[str, Any]]:
    """Normalise les Event d'un EventStore en dicts homogènes."""
    out: list[dict[str, Any]] = []
    for ev in store.replay(pipeline_id):
        ts = getattr(ev, "timestamp", None)
        out.append(
            {
                "type": getattr(ev, "type", None),
                "source": getattr(ev, "source", None),
                "payload": getattr(ev, "payload", {}) or {},
                "timestamp": ts.isoformat() if isinstance(ts, datetime) else ts,
            }
        )
    return out


def _collect_events(source: Any, pipeline_id: str) -> list[dict[str, Any]]:
    # Duck-typing : un EventStore expose .replay(); sinon on traite comme un dossier.
    if hasattr(source, "replay") and callable(getattr(source, "replay")):
        events = _load_from_store(source, pipeline_id)
    else:
        events = _load_from_directory(Path(source), pipeline_id)

    events.sort(key=lambda e: e.get("timestamp") or "")
    return events


# ═══════════════════════════════════════════════════════════════════════════
# Résumés de payload
# ═══════════════════════════════════════════════════════════════════════════


def _fmt(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"


# Decision-metric label read from payload["metric"]; events without it (every
# classification event) keep the historical "auc" / "AUC" wording.
_METRIC_LABELS = {"r2": "R²"}


def _metric_key(p: dict[str, Any]) -> str:
    return str(p.get("metric") or "auc")


def _metric_label(metric: str | None) -> str:
    return _METRIC_LABELS.get(metric or "auc", "AUC")


def _payload_summary(etype: str, p: dict[str, Any]) -> str:
    if etype == "planner.plan_created":
        c = p.get("constraints", {}) or {}
        return (
            f"template={p.get('template')}, steps={len(p.get('steps', []))}, "
            f"max_llm_calls={c.get('max_llm_calls')}, "
            f"min_{_metric_key(p)}={c.get('min_auc_threshold')}"
        )
    if etype == "evaluator.validation_passed":
        return "passed=True"
    if etype == "evaluator.validation_failed":
        errors = p.get("errors", [])
        return f"passed=False, errors={len(errors)}: {errors[:2]}"
    if etype == "evaluator.eval_done":
        return (
            f"status={p.get('status')}, {_metric_key(p)}={_fmt(p.get('auc'))}, "
            f"f1={_fmt(p.get('f1'))}, threshold={_fmt(p.get('threshold'))}"
        )
    if etype == "executor.job_started":
        return "pipeline starting…"
    if etype == "executor.job_completed":
        models = list((p.get("models") or {}).keys())
        return f"best_model={p.get('best_model')}, models={models}"
    if etype == "executor.job_failed":
        step = p.get("step")
        return f"step={step}, error={(p.get('error') or '')[:120]}"
    if etype == "llm.call_logged":
        return (
            f"provider={p.get('provider')}, in={p.get('input_tokens')} tok, "
            f"out={p.get('output_tokens')} tok, "
            f"cost=${float(p.get('estimated_cost_usd', 0)):.6f}"
        )
    if etype == "llm.suggestions_rejected":
        return f"rejected={p.get('rejected')}, reason={p.get('reason')}"
    if etype == "planner.llm_call_requested":
        return (
            f"{_metric_key(p)}={_fmt(p.get('auc'))}, threshold={_fmt(p.get('threshold'))}, "
            f"remaining_calls={p.get('remaining_calls')}"
        )
    if etype == "planner.llm_suggestions_validated":
        return f"suggestions={p.get('suggestions')}"
    if etype == "evaluator.drift_detected":
        return (
            f"features={p.get('features')}, max={p.get('max_feature')} "
            f"PSI={p.get('max_psi')} (seuil {p.get('threshold')})"
        )
    if etype == "evaluator.drift_halt":
        return (
            f"ARRÊT PRÉVENTIF — features={p.get('features')}, "
            f"max PSI={p.get('max_psi')} ≥ halt {p.get('halt_threshold')}"
        )
    if etype == "planner.suggestion_applied":
        return (
            f"applied={p.get('applied_now')}, "
            f"{p.get('auc_before')}→{p.get('auc_after')} "
            f"(Δ{p.get('delta_auc')}), passed={p.get('passed')}"
        )
    if etype == "planner.suggestions_reverted":
        return (
            f"ANNULÉES={p.get('reverted')}, {p.get('score_before')}→{p.get('score_after')} "
            f"< meilleur {p.get('best_score')}, retenues={p.get('applied_cumulative')}"
        )
    items =[(k, v) for k, v in p.items() if k != "pipeline_id"][:4]
    return ", ".join(f"{k}={v}" for k, v in items)


_TARGET_RE = re.compile(r"Target column '([^']+)' not found")


def _condense_cause(error: str) -> str:
    """Cause lisible et condensée à partir du message d'erreur brut."""
    if not error:
        return "cause inconnue"
    # Retire un éventuel préfixe "TypeErreur: ".
    msg = error.split(": ", 1)[1] if ": " in error else error
    m = _TARGET_RE.search(error)
    if m:
        return f"colonne cible « {m.group(1)} » absente du dataset"
    return msg.strip()


def _split_error_type(error: str) -> str | None:
    if ": " in error:
        candidate = error.split(": ", 1)[0]
        # Heuristique : un nom d'exception est un identifiant simple.
        if candidate and " " not in candidate:
            return candidate
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Construction du ReplayResult
# ═══════════════════════════════════════════════════════════════════════════


def _detect_failure(events: list[dict[str, Any]]) -> FailurePoint | None:
    """Premier événement de défaillance technique, le cas échéant."""
    for i, ev in enumerate(events):
        etype = ev.get("type")
        if etype not in _TECH_FAIL_TYPES:
            continue
        p = ev.get("payload", {}) or {}
        if etype == _TECH_FAIL_EXECUTION:
            error = p.get("error") or ""
            return FailurePoint(
                kind="execution",
                step=p.get("step"),
                action=p.get("action"),
                error_type=_split_error_type(error),
                cause=_condense_cause(error),
                error=error,
                event_index=i,
            )
        # validation_failed
        errors = p.get("errors", [])
        cause = "; ".join(str(e) for e in errors) if errors else "plan invalide"
        return FailurePoint(
            kind="validation",
            step=None,
            action=None,
            error_type="ValidationError",
            cause=cause,
            error=str(errors),
            event_index=i,
        )
    return None


def _render_text(result: ReplayResult) -> str:
    out: list[str] = []
    out.append(_SEP)
    out.append(f"  Replay pipeline — {result.pipeline_id}")
    out.append(f"  {len(result.events)} événement(s)")
    out.append(_SEP)
    out.append("")

    # ── Verdict en tête ──────────────────────────────────────────────────────
    if result.has_technical_failure and result.failure is not None:
        f = result.failure
        out.append(f"  ⛔ {MARKER_FAILURE_POINT}")
        if f.kind == "execution":
            etape = f.step or "(étape inconnue)"
            action = f" (action: {f.action})" if f.action else ""
            out.append(f"     Étape : {etape}{action}")
            out.append(f"     Type  : {f.error_type or 'Exception'}")
            out.append(f"     Cause : {f.cause}")
            out.append(f"     ÉCHEC à l'étape « {etape} » : {f.cause}")
        else:
            out.append("     Validation du plan refusée par l'Evaluator.")
            out.append(f"     Cause : {f.cause}")
    elif result.preventive_halt:
        # Catégorie distincte : succès du garde-fou, PAS une panne.
        info = result.halt_info or {}
        out.append(f"  🛡️ {MARKER_PREVENTIVE_HALT} (garde-fou — succès, pas une panne)")
        out.append(
            f"     features={info.get('features')}, "
            f"max PSI={info.get('max_psi')} ≥ halt {info.get('halt_threshold')}"
        )
        out.append("     Le pipeline a été suspendu AVANT entraînement sur dérive sévère.")
    else:
        out.append(
            f"  ✅ {MARKER_NO_TECH_FAIL} ; "
            f"statut métier final : {result.final_business_status}"
        )
        if result.final_auc is not None:
            out.append(
                f"     {_metric_label(result.final_metric)} finale = {_fmt(result.final_auc)} "
                f"(seuil {_fmt(result.threshold)}), best_model = {result.best_model}"
            )

    # ── Dérive détectée (informationnelle ; au-dessus du verdict de séquence) ──
    if result.drift is not None and result.drift.features:
        out.append("")
        for feat in result.drift.features:
            val = result.drift.psi.get(feat)
            val_s = f"{val:.2f}" if isinstance(val, (int, float)) else "—"
            out.append(
                f"  ⚠️ {MARKER_DRIFT} : feature {feat}, "
                f"PSI={val_s} > seuil {result.drift.threshold}"
            )
    out.append("")
    out.append(_THIN)
    out.append("  Séquence chronologique")
    out.append(_THIN)

    # ── Séquence ─────────────────────────────────────────────────────────────
    fail_idx = result.failure.event_index if result.failure else None
    for i, ev in enumerate(result.events):
        tag = "   <<< POINT DE DÉFAILLANCE" if i == fail_idx else ""
        out.append(f"[{ev.timestamp}]  {ev.source}  |  {ev.type}{tag}")
        out.append(f"    {ev.summary}")
        # Contexte envoyé au LLM lors d'un appel.
        if ev.type == "llm.call_logged":
            out.append(f"    {MARKER_PROMPT_START}")
            for line in str(ev.payload.get("prompt", "")).splitlines():
                out.append(f"    | {line}")
            out.append(f"    {MARKER_PROMPT_END}")
            out.append(f"    {MARKER_RESPONSE_START}")
            for line in str(ev.payload.get("response", "")).splitlines():
                out.append(f"    | {line}")
            out.append(f"    {MARKER_RESPONSE_END}")
        out.append("")

    out.append(_SEP)
    return "\n".join(out)


def replay_pipeline(pipeline_id: str, source: Any) -> ReplayResult:
    """Reconstruit la trace de *pipeline_id* depuis *source*.

    *source* : un répertoire (str | Path) scanné récursivement, ou un EventStore.
    Renvoie un ``ReplayResult`` (objet structuré) dont l'attribut ``.text``
    contient l'affichage humain lisible.
    """
    raw = _collect_events(source, pipeline_id)

    result = ReplayResult(pipeline_id=pipeline_id)

    if not raw:
        result.text = (
            f"{_SEP}\n  Replay pipeline — {pipeline_id}\n"
            f"  Aucun événement trouvé pour ce pipeline.\n{_SEP}\n"
        )
        return result

    # Événements normalisés.
    result.events = [
        ReplayEvent(
            timestamp=str(ev.get("timestamp")),
            source=str(ev.get("source")),
            type=str(ev.get("type")),
            summary=_payload_summary(ev.get("type"), ev.get("payload", {}) or {}),
            payload=ev.get("payload", {}) or {},
        )
        for ev in raw
    ]

    # Défaillance technique.
    result.failure = _detect_failure(raw)
    result.has_technical_failure = result.failure is not None

    # Statut métier (dernier eval_done) + best_model + appels LLM + dérive.
    last_eval = None
    last_job = None
    last_drift = None
    halt_payload = None
    for ev in raw:
        etype = ev.get("type")
        p = ev.get("payload", {}) or {}
        if etype == "evaluator.eval_done":
            last_eval = p
        elif etype == "executor.job_completed":
            last_job = p
        elif etype == "llm.call_logged":
            result.llm_calls.append(p)
        elif etype == "evaluator.drift_detected":
            last_drift = p
        elif etype == "evaluator.drift_halt":
            halt_payload = p

    if last_eval is not None:
        result.final_business_status = last_eval.get("status", "UNKNOWN")
        result.final_auc = last_eval.get("auc")
        result.final_metric = last_eval.get("metric")
        result.threshold = last_eval.get("threshold")
    if last_job is not None:
        result.best_model = last_job.get("best_model")

    # Dérive (catégorie séparée des défaillances techniques).
    if last_drift is not None:
        result.drift = DriftInfo(
            features=list(last_drift.get("features", [])),
            psi=dict(last_drift.get("psi", {})),
            threshold=last_drift.get("threshold", 0.2),
            max_feature=last_drift.get("max_feature"),
            max_psi=last_drift.get("max_psi"),
        )
    if halt_payload is not None:
        # Arrêt préventif = succès du garde-fou, jamais une défaillance technique.
        result.preventive_halt = True
        result.halt_info = halt_payload

    result.text = _render_text(result)
    return result
