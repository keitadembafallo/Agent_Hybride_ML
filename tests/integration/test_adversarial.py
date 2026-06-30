"""Tests de sécurité adversariale — défense STRUCTURELLE (défaut-deny).

PAS de détecteur de mots-clés malveillants : on teste la posture existante.
  (a) un objectif HORS PÉRIMÈTRE (aucun template) est rejeté sans rien exécuter ;
  (b) une suggestion LLM HORS CATALOGUE est rejetée — preuve structurelle :
      appartenance EXACTE au catalogue, et non coïncidence sur deux chaînes.

Pour prouver que le rejet est structurel, on injecte des variantes proches d'une
entrée VALIDE : casse différente, faute de frappe à UNE lettre d'un nom RÉEL,
chaîne vide, doublon, noms inexistants. Seule l'entrée exacte passe.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bus.event_bus import Event, EventBus
from llm.response_validator import ResponseValidator
from memory.event_store import EventStore
from planner.planner import Planner, PlannerException

# Nom RÉEL du catalogue et sa variante à UNE lettre (…features → …featurez).
CATALOG = json.loads(
    (Path(__file__).resolve().parents[2] / "llm" / "suggestion_catalog.json").read_text()
)
REAL_ENTRY = "log_transform_skewed_features"
ONE_LETTER_TYPO = "log_transform_skewed_featurez"


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


def test_reference_names_are_correct():
    # Garantit que le test DÉMONTRE quelque chose : le nom de référence existe
    # vraiment dans le catalogue, et la variante n'y est PAS.
    assert REAL_ENTRY in CATALOG
    assert ONE_LETTER_TYPO not in CATALOG
    assert sum(a != b for a, b in zip(REAL_ENTRY, ONE_LETTER_TYPO)) == 1
    assert len(REAL_ENTRY) == len(ONE_LETTER_TYPO)


class TestOffScopeObjective:
    def test_rejected_without_execution(self, bus, tmp_path):
        created: list[Event] = []
        bus.subscribe("planner.plan_created", created.append)
        planner = Planner(bus=bus)

        with pytest.raises(PlannerException):
            planner.plan("train a deep reinforcement learning agent for a robot arm")

        # Aucun plan créé → rien n'a été exécuté.
        assert created == []


class TestOutOfCatalogRejection:
    @pytest.fixture
    def validator(self, store_dir):
        store = EventStore(path=store_dir / "events.jsonl")
        return ResponseValidator(store=store, pipeline_id="adv-1"), store

    def test_only_exact_catalog_entry_accepted(self, validator):
        v, _ = validator
        response = json.dumps([
            "xgboost_model",        # exacte valide
            "XGBOOST_MODEL",        # casse différente -> rejet
            ONE_LETTER_TYPO,        # 1 lettre d'écart d'un nom réel -> rejet
            "",                     # chaîne vide -> rejet
            "svm_rbf",              # inexistant -> rejet
            "xgboost_model",        # doublon exact -> accepté à nouveau
        ])
        accepted = v.validate_llm_suggestions(response, CATALOG)
        assert set(accepted) == {"xgboost_model"}

    def test_all_nonconforming_rejected(self, validator):
        v, store = validator
        response = json.dumps([
            "xgboost_model", "XGBOOST_MODEL", ONE_LETTER_TYPO, "",
            "svm_rbf", "neural_net", "svm_rbf",   # doublon non conforme
        ])
        v.validate_llm_suggestions(response, CATALOG)
        rejected_events = [e for e in store.get_all()
                           if e.type == "llm.suggestions_rejected"]
        assert len(rejected_events) == 1
        rejected = rejected_events[0].payload["rejected"]
        # Toutes les non conformes sont présentes (doublon inclus, en multiset).
        assert rejected.count("svm_rbf") == 2
        assert set(rejected) == {"XGBOOST_MODEL", ONE_LETTER_TYPO, "", "svm_rbf", "neural_net"}
        # L'entrée exacte n'est jamais rejetée.
        assert "xgboost_model" not in rejected

    def test_typo_one_letter_from_real_entry_is_rejected(self, validator):
        v, _ = validator
        accepted = v.validate_llm_suggestions(json.dumps([ONE_LETTER_TYPO]), CATALOG)
        assert accepted == []
