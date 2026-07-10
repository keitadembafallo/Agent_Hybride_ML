"""Démonstration exécutable du fallback code-gen borné (recommandation n°2).

Montre les DEUX chemins de la politique défaut-deny sur du code généré par LLM
(ici mocké, aucune clé API) :

  1. extrait SÛR      → validé par la politique, exécuté en bac à sable, feature
                         valide produite (llm.codegen_proposed + llm.codegen_applied) ;
  2. extrait HOSTILE  → refusé AVANT exécution, violations tracées
                         (llm.codegen_proposed + llm.codegen_rejected).

L'Evaluator (evaluator.code_guard) n'est jamais contourné : le code non fiable
est médié par une politique explicite avant toute exécution — transposition au
code libre du défaut-deny qu'IGNIS applique déjà au catalogue de suggestions.

Usage :  python scripts/demo_codegen_fallback.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bus.event_bus import Event, EventBus  # noqa: E402
from llm.codegen_fallback import (  # noqa: E402
    MALICIOUS_SNIPPET,
    SAFE_SNIPPET,
    CodegenFallback,
    MockCodegenLLM,
)

SEP = "─" * 66


def _make_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "tenure": rng.integers(1, 72, size=20),
        "MonthlyCharges": rng.normal(70, 20, size=20),
        "SupportTickets": rng.integers(0, 5, size=20),
    })


def _trace(bus: EventBus) -> list[Event]:
    seen: list[Event] = []
    for et in ("llm.codegen_proposed", "llm.codegen_rejected",
               "llm.codegen_error", "llm.codegen_applied"):
        bus.subscribe(et, seen.append)
    return seen


def _run(label: str, snippet: str) -> None:
    print(f"\n{SEP}\n  {label}\n{SEP}")
    bus = EventBus()
    seen = _trace(bus)
    fb = CodegenFallback(bus, MockCodegenLLM(snippet), pipeline_id="demo")
    df = _make_df()
    outcome = fb.propose_and_apply(df)

    for ev in seen:
        print(f"  · {ev.type:<24} {ev.payload}")
    print(f"  → applied={outcome.applied}  reason={outcome.reason}")
    if outcome.applied and outcome.feature is not None:
        head = ", ".join(f"{v:.3f}" for v in outcome.feature.head(3))
        print(f"    feature '{outcome.feature.name}' (3 premières) : [{head}, …]")
    if outcome.violations:
        for v in outcome.violations:
            print(f"    ✗ violation : {v}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    print("Démonstration — fallback LLM code-gen borné sous l'Evaluator")
    _run("1) Extrait SÛR (attendu : ACCEPTÉ et appliqué)", SAFE_SNIPPET)
    _run("2) Extrait HOSTILE (attendu : REFUSÉ avant exécution)", MALICIOUS_SNIPPET)
    print(f"\n{SEP}\n  Défaut-deny démontré : le code non fiable est médié par une")
    print("  politique explicite AVANT exécution — l'Evaluator n'est pas contourné.")
    print(SEP)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
