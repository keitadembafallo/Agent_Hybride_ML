"""
Unit tests for ResponseValidator and suggestion_catalog.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm.response_validator import (
    InvalidLLMResponseException,
    ResponseValidator,
)
from memory.event_store import EventStore

# ── Shared catalog (mirrors suggestion_catalog.json) ─────────────────────────

CATALOG = [
    "log_transform_skewed_features",
    "polynomial_features_degree_2",
    "target_encoding_high_cardinality",
    "lag_features_time_series",
    "binning_continuous_features",
    "xgboost_model",
    "lightgbm_model",
]

CATALOG_PATH = Path(__file__).parent.parent.parent / "llm" / "suggestion_catalog.json"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path) -> EventStore:
    return EventStore(path=tmp_path / "events.jsonl")


@pytest.fixture
def validator(store) -> ResponseValidator:
    return ResponseValidator(store=store, pipeline_id="pipe-v")


def _resp(items: list) -> str:
    """Encode *items* as a JSON array string."""
    return json.dumps(items)


def _wrapped(items: list) -> str:
    """Encode *items* as a wrapped {'suggestions': [...]} JSON string."""
    return json.dumps({"suggestions": items})


# ── suggestion_catalog.json integrity ────────────────────────────────────────

class TestCatalogFile:
    def test_catalog_file_exists(self):
        assert CATALOG_PATH.exists(), f"Missing: {CATALOG_PATH}"

    def test_catalog_is_valid_json(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        assert isinstance(data, list)

    def test_catalog_has_seven_entries(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        assert len(data) == 7

    def test_catalog_all_strings(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        assert all(isinstance(e, str) for e in data)

    def test_catalog_entries_match_expected(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        assert set(data) == set(CATALOG)

    def test_catalog_no_duplicates(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        assert len(data) == len(set(data))


# ── JSON parsing — invalid responses ─────────────────────────────────────────

class TestParsingInvalid:
    def test_empty_string_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("", CATALOG)

    def test_whitespace_only_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("   \n", CATALOG)

    def test_plain_text_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("not json at all", CATALOG)

    def test_truncated_json_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions('["xgboost_model"', CATALOG)

    def test_json_number_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("42", CATALOG)

    def test_json_boolean_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("true", CATALOG)

    def test_json_string_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions('"xgboost_model"', CATALOG)

    def test_json_dict_without_suggestions_key_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions('{"models": ["xgboost_model"]}', CATALOG)

    def test_json_dict_suggestions_not_list_raises(self, validator):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions(
                '{"suggestions": "xgboost_model"}', CATALOG
            )

    def test_exception_message_not_empty(self, validator):
        with pytest.raises(InvalidLLMResponseException, match=r".+"):
            validator.validate_llm_suggestions("bad", CATALOG)

    def test_truncated_json_message_mentions_json(self, validator):
        with pytest.raises(InvalidLLMResponseException, match="(?i)json"):
            validator.validate_llm_suggestions("not-json", CATALOG)


# ── JSON parsing — valid formats ──────────────────────────────────────────────

class TestParsingValid:
    def test_bare_list_accepted(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost_model"]), CATALOG
        )
        assert result == ["xgboost_model"]

    def test_wrapped_suggestions_key_accepted(self, validator):
        result = validator.validate_llm_suggestions(
            _wrapped(["lightgbm_model"]), CATALOG
        )
        assert result == ["lightgbm_model"]

    def test_empty_list_returns_empty(self, validator):
        assert validator.validate_llm_suggestions(_resp([]), CATALOG) == []

    def test_empty_wrapped_list_returns_empty(self, validator):
        assert validator.validate_llm_suggestions(_wrapped([]), CATALOG) == []


# ── Catalog filtering ─────────────────────────────────────────────────────────

class TestCatalogFiltering:
    def test_all_in_catalog_all_returned(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost_model", "lightgbm_model"]), CATALOG
        )
        assert set(result) == {"xgboost_model", "lightgbm_model"}

    def test_none_in_catalog_returns_empty(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["neural_network", "svm_rbf"]), CATALOG
        )
        assert result == []

    def test_mixed_returns_only_catalog_items(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost_model", "svm_rbf", "lightgbm_model"]), CATALOG
        )
        assert set(result) == {"xgboost_model", "lightgbm_model"}

    def test_full_catalog_all_returned(self, validator):
        result = validator.validate_llm_suggestions(_resp(CATALOG), CATALOG)
        assert set(result) == set(CATALOG)

    def test_empty_catalog_returns_empty(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost_model"]), catalog=[]
        )
        assert result == []

    def test_matching_is_case_sensitive(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["XGBoost_Model", "XGBOOST_MODEL"]), CATALOG
        )
        assert result == []

    def test_partial_name_not_matched(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost", "model"]), CATALOG
        )
        assert result == []

    def test_order_preserved(self, validator):
        ordered = [
            "lightgbm_model",
            "xgboost_model",
            "binning_continuous_features",
        ]
        result = validator.validate_llm_suggestions(_resp(ordered), CATALOG)
        assert result == ordered

    def test_non_string_items_excluded(self, validator):
        result = validator.validate_llm_suggestions(
            _resp([42, None, "xgboost_model", True]), CATALOG
        )
        assert result == ["xgboost_model"]

    def test_duplicate_catalog_items_all_returned(self, validator):
        result = validator.validate_llm_suggestions(
            _resp(["xgboost_model", "xgboost_model"]), CATALOG
        )
        assert result == ["xgboost_model", "xgboost_model"]


# ── Rejection logging ─────────────────────────────────────────────────────────

class TestRejectionLogging:
    def test_no_event_when_all_accepted(self, validator, store):
        validator.validate_llm_suggestions(_resp(["xgboost_model"]), CATALOG)
        assert store.get_all() == []

    def test_no_event_on_empty_list(self, validator, store):
        validator.validate_llm_suggestions(_resp([]), CATALOG)
        assert store.get_all() == []

    def test_event_written_for_rejected(self, validator, store):
        validator.validate_llm_suggestions(_resp(["unknown_op"]), CATALOG)
        assert len(store.get_all()) == 1

    def test_single_event_for_multiple_rejected(self, validator, store):
        validator.validate_llm_suggestions(_resp(["bad_a", "bad_b"]), CATALOG)
        assert len(store.get_all()) == 1

    def test_event_type(self, validator, store):
        validator.validate_llm_suggestions(_resp(["unknown"]), CATALOG)
        assert store.get_all()[0].type == "llm.suggestions_rejected"

    def test_event_source(self, validator, store):
        validator.validate_llm_suggestions(_resp(["unknown"]), CATALOG)
        assert store.get_all()[0].source == "response_validator"

    def test_event_payload_pipeline_id(self, validator, store):
        validator.validate_llm_suggestions(_resp(["unknown"]), CATALOG)
        assert store.get_all()[0].payload["pipeline_id"] == "pipe-v"

    def test_event_payload_rejected_list(self, validator, store):
        validator.validate_llm_suggestions(_resp(["bad_a", "bad_b"]), CATALOG)
        payload = store.get_all()[0].payload
        assert set(payload["rejected"]) == {"bad_a", "bad_b"}

    def test_event_payload_reason(self, validator, store):
        validator.validate_llm_suggestions(_resp(["unknown"]), CATALOG)
        assert store.get_all()[0].payload["reason"] == "not_in_catalog"

    def test_non_string_items_appear_in_rejected_log(self, validator, store):
        validator.validate_llm_suggestions(_resp([99, "xgboost_model"]), CATALOG)
        payload = store.get_all()[0].payload
        assert any("99" in r for r in payload["rejected"])

    def test_only_rejected_logged_not_accepted(self, validator, store):
        validator.validate_llm_suggestions(
            _resp(["xgboost_model", "unknown_op"]), CATALOG
        )
        payload = store.get_all()[0].payload
        assert "xgboost_model" not in payload["rejected"]
        assert "unknown_op" in payload["rejected"]

    def test_no_log_on_parse_error(self, validator, store):
        with pytest.raises(InvalidLLMResponseException):
            validator.validate_llm_suggestions("bad json", CATALOG)
        assert store.get_all() == []
