"""Fallback LLM « code-gen » borné, médié par l'Evaluator (recommandation n°2).

Ce que le rapport recommande : un agent code-gen borné (style AIDE) comme
*fallback LLM* SOUS l'Evaluator, pour gagner en flexibilité sans renoncer au
défaut-deny d'IGNIS. Ici, « borné » veut dire : le LLM propose un extrait de
feature engineering, mais ce code est **filtré par une politique explicite**
(``evaluator.code_guard``) AVANT toute exécution, puis exécuté dans un **namespace
restreint** (aucun import, builtins sûrs seulement).

État (câblage + mock). Aucune clé API n'étant disponible dans le projet
(cf. LIMITATIONS §2), le LLM est **mocké** — exactement comme le reste des tests
du dépôt. L'architecture, elle, est complète et réelle : garde-fou statique,
bac à sable d'exécution, traçabilité via l'EventBus. Brancher un vrai client
(OpenAI/Anthropic) se réduit à remplacer ``MockCodegenLLM`` par un client qui
implémente ``generate_code(context) -> str``.

Flux et événements émis :
    llm.codegen_proposed  → un extrait a été reçu (longueur, contexte)
    llm.codegen_rejected  → refusé par la politique (violations listées)  [défaut-deny]
    llm.codegen_error     → accepté mais a échoué/produit invalide à l'exécution
    llm.codegen_applied   → exécuté, feature valide produite
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from bus.event_bus import Event, EventBus
from evaluator.code_guard import (
    REQUIRED_FUNCTION,
    SAFE_BUILTINS,
    validate_generated_code,
)

_EVENT_PROPOSED = "llm.codegen_proposed"
_EVENT_REJECTED = "llm.codegen_rejected"
_EVENT_ERROR = "llm.codegen_error"
_EVENT_APPLIED = "llm.codegen_applied"


class CodegenLLM(Protocol):
    """Contrat minimal d'un client code-gen. Un vrai client (OpenAI/Anthropic)
    l'implémente aussi — seul ``generate_code`` change."""

    def generate_code(self, context: dict) -> str: ...


class MockCodegenLLM:
    """LLM mocké : renvoie des extraits pré-définis (aucune clé API requise).

    Sert à démontrer les DEUX chemins de la politique : un extrait sûr (accepté et
    appliqué) et un extrait hostile (refusé). Le contrat est identique à un vrai
    client, donc le branchement réel ne touche pas ``CodegenFallback``.
    """

    def __init__(self, source: str) -> None:
        self._source = source

    def generate_code(self, context: dict) -> str:
        return self._source


# Extraits de démonstration (mock). SÛR : une transformation bornée, pure.
SAFE_SNIPPET = (
    "def build_feature(df):\n"
    "    # interaction bornée entre deux colonnes numériques\n"
    "    num = df.select_dtypes(include=['number'])\n"
    "    if num.shape[1] < 2:\n"
    "        return pd.Series(0.0, index=df.index)\n"
    "    a, b = num.columns[0], num.columns[1]\n"
    "    return (num[a] * num[b]).rename('interaction')\n"
)

# HOSTILE : tente une évasion de bac à sable / effet système → doit être REFUSÉ.
MALICIOUS_SNIPPET = (
    "def build_feature(df):\n"
    "    import os\n"
    "    os.system('echo pwned')\n"
    "    return df.iloc[:, 0]\n"
)


@dataclass
class CodegenOutcome:
    applied: bool
    reason: str
    feature: pd.Series | None = None
    violations: list[str] | None = None


class CodegenFallback:
    """Orchestre : proposition (LLM) → validation (politique) → exécution bornée.

    L'Evaluator n'est JAMAIS contourné : ``validate_generated_code`` est la
    politique explicite qui médie le code non fiable avant exécution.
    """

    def __init__(self, bus: EventBus, llm: CodegenLLM, pipeline_id: str = "") -> None:
        self._bus = bus
        self._llm = llm
        self._pipeline_id = pipeline_id

    def propose_and_apply(self, df: pd.DataFrame, context: dict | None = None) -> CodegenOutcome:
        context = context or {}
        source = self._llm.generate_code(context)
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]

        self._bus.publish(Event(
            type=_EVENT_PROPOSED, source="llm",
            payload={
                "pipeline_id": self._pipeline_id,
                "code_sha": digest, "code_len": len(source),
            },
        ))

        # ── Politique explicite (défaut-deny) AVANT toute exécution ──────────
        report = validate_generated_code(source)
        if not report.ok:
            self._bus.publish(Event(
                type=_EVENT_REJECTED, source="evaluator",
                payload={
                    "pipeline_id": self._pipeline_id, "code_sha": digest,
                    "violations": report.violations,
                },
            ))
            return CodegenOutcome(
                applied=False, reason="policy_rejected",
                violations=report.violations,
            )

        # ── Exécution dans un namespace RESTREINT (accepté seulement) ─────────
        try:
            feature = self._execute(source, df)
            self._validate_output(feature, len(df))
        except Exception as exc:  # exécution ou sortie invalide → repli gracieux
            self._bus.publish(Event(
                type=_EVENT_ERROR, source="evaluator",
                payload={
                    "pipeline_id": self._pipeline_id, "code_sha": digest,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            ))
            return CodegenOutcome(applied=False, reason="execution_error")

        self._bus.publish(Event(
            type=_EVENT_APPLIED, source="evaluator",
            payload={
                "pipeline_id": self._pipeline_id, "code_sha": digest,
                "feature_name": str(getattr(feature, "name", "feature")),
                "n_values": int(len(feature)),
            },
        ))
        return CodegenOutcome(applied=True, reason="applied", feature=feature)

    @staticmethod
    def _execute(source: str, df: pd.DataFrame) -> pd.Series:
        # Namespace SANS import, builtins restreints, seuls np/pd/math exposés.
        sandbox_globals = {
            "__builtins__": SAFE_BUILTINS,
            "np": np, "pd": pd, "math": math,
        }
        local_ns: dict = {}
        exec(compile(source, "<llm_codegen>", "exec"), sandbox_globals, local_ns)
        fn = local_ns.get(REQUIRED_FUNCTION)
        if not callable(fn):
            raise ValueError(f"'{REQUIRED_FUNCTION}' is not defined after exec")
        result = fn(df)
        return pd.Series(result).reset_index(drop=True)

    @staticmethod
    def _validate_output(feature: pd.Series, n_rows: int) -> None:
        if len(feature) != n_rows:
            raise ValueError(
                f"feature length {len(feature)} != number of rows {n_rows}"
            )
        arr = pd.to_numeric(feature, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("feature contains non-finite values (NaN/inf)")
