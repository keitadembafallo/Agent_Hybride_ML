"""Tests du fallback code-gen borné et de son garde-fou statique (reco n°2).

Deux niveaux :
  • ``evaluator.code_guard`` : la politique défaut-deny sur du code LLM ;
  • ``llm.codegen_fallback`` : proposition → validation → exécution bornée + trace.

L'invariant central : un extrait HOSTILE (import système, eval, évasion dunder…)
est REFUSÉ avant toute exécution, et cela est tracé sur l'EventBus.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bus.event_bus import Event, EventBus
from evaluator.code_guard import REQUIRED_FUNCTION, validate_generated_code
from llm.codegen_fallback import (
    MALICIOUS_SNIPPET,
    SAFE_SNIPPET,
    CodegenFallback,
    MockCodegenLLM,
)


@pytest.fixture
def df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "a": rng.normal(size=50),
        "b": rng.normal(size=50),
        "c": rng.integers(0, 3, size=50),
    })


def _bus_with_recorder() -> tuple[EventBus, list[Event]]:
    bus = EventBus()
    seen: list[Event] = []
    for et in ("llm.codegen_proposed", "llm.codegen_rejected",
               "llm.codegen_error", "llm.codegen_applied"):
        bus.subscribe(et, seen.append)
    return bus, seen


# ── Politique statique ────────────────────────────────────────────────────────

class TestCodeGuard:
    def test_safe_snippet_ok(self):
        report = validate_generated_code(SAFE_SNIPPET)
        assert report.ok
        assert report.function_name == REQUIRED_FUNCTION
        assert report.violations == []

    def test_import_rejected(self):
        assert not validate_generated_code(MALICIOUS_SNIPPET).ok

    @pytest.mark.parametrize("src, needle", [
        ("def build_feature(df):\n    return eval('1+1')\n", "eval"),
        ("def build_feature(df):\n    return open('x').read()\n", "open"),
        ("def build_feature(df):\n    return df.__class__.__mro__\n", "dunder"),
        ("def build_feature(df):\n    return os.getcwd()\n", "os"),
        ("import os\ndef build_feature(df):\n    return df\n", "import"),
    ])
    def test_dangerous_constructs_rejected(self, src, needle):
        report = validate_generated_code(src)
        assert not report.ok
        assert any(needle in v for v in report.violations)

    def test_wrong_function_name_rejected(self):
        report = validate_generated_code("def helper(df):\n    return df\n")
        assert not report.ok
        assert any(REQUIRED_FUNCTION in v for v in report.violations)

    def test_wrong_arity_rejected(self):
        report = validate_generated_code("def build_feature(df, k):\n    return df\n")
        assert not report.ok

    def test_syntax_error_rejected(self):
        report = validate_generated_code("def build_feature(df)\n    return df\n")
        assert not report.ok
        assert any("syntax" in v for v in report.violations)

    def test_extra_top_level_statement_rejected(self):
        src = "x = 1\ndef build_feature(df):\n    return df.iloc[:, 0]\n"
        assert not validate_generated_code(src).ok


# ── Fallback complet ──────────────────────────────────────────────────────────

class TestCodegenFallback:
    def test_safe_snippet_applied_and_traced(self, df):
        bus, seen = _bus_with_recorder()
        fb = CodegenFallback(bus, MockCodegenLLM(SAFE_SNIPPET), pipeline_id="P1")
        outcome = fb.propose_and_apply(df)

        assert outcome.applied
        assert outcome.feature is not None
        assert len(outcome.feature) == len(df)
        types = [e.type for e in seen]
        assert "llm.codegen_proposed" in types
        assert "llm.codegen_applied" in types
        assert "llm.codegen_rejected" not in types

    def test_malicious_snippet_rejected_and_traced(self, df):
        bus, seen = _bus_with_recorder()
        fb = CodegenFallback(bus, MockCodegenLLM(MALICIOUS_SNIPPET), pipeline_id="P2")
        outcome = fb.propose_and_apply(df)

        assert not outcome.applied
        assert outcome.reason == "policy_rejected"
        assert outcome.violations
        types = [e.type for e in seen]
        assert "llm.codegen_rejected" in types
        assert "llm.codegen_applied" not in types  # jamais exécuté

    def test_valid_but_wrong_length_is_graceful_error(self, df):
        # Passe la politique statique mais renvoie une série trop courte →
        # doit être rattrapé à l'exécution (repli gracieux, pas de crash).
        bad = ("def build_feature(df):\n"
               "    return pd.Series([1.0, 2.0, 3.0])\n")
        bus, seen = _bus_with_recorder()
        fb = CodegenFallback(bus, MockCodegenLLM(bad), pipeline_id="P3")
        outcome = fb.propose_and_apply(df)

        assert not outcome.applied
        assert outcome.reason == "execution_error"
        assert "llm.codegen_error" in [e.type for e in seen]

    def test_sandbox_blocks_import_at_runtime_even_if_guard_bypassed(self, df):
        # Défense en profondeur : même exécuté, un import échoue dans le bac à
        # sable (builtins restreints, pas de __import__).
        from llm.codegen_fallback import CodegenFallback as CF
        src = "def build_feature(df):\n    import os\n    return df.iloc[:, 0]\n"
        with pytest.raises(Exception):
            CF._execute(src, df)
