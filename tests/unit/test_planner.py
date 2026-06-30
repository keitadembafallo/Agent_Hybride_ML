import pytest
from pathlib import Path
from unittest.mock import MagicMock

from bus.event_bus import Event, EventBus
from planner.planner import Plan, Planner, PlannerException


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def planner(bus) -> Planner:
    """Planner pointing at the real templates directory."""
    return Planner(bus=bus)


@pytest.fixture
def captured(bus) -> list[Event]:
    """Collect every planner.plan_created event published on the bus."""
    events: list[Event] = []
    bus.subscribe("planner.plan_created", events.append)
    return events


# ── Scenario 1 : nominal objective ───────────────────────────────────────────

class TestNominalObjective:
    OBJECTIVE = "Train a tabular classification model on a CSV dataset"

    def test_returns_plan(self, planner):
        result = planner.plan(self.OBJECTIVE)
        assert isinstance(result, Plan)

    def test_plan_has_uuid_pipeline_id(self, planner):
        import uuid
        plan = planner.plan(self.OBJECTIVE)
        uuid.UUID(plan.pipeline_id)  # raises if invalid

    def test_plan_pipeline_id_unique_per_call(self, planner):
        p1 = planner.plan(self.OBJECTIVE)
        p2 = planner.plan(self.OBJECTIVE)
        assert p1.pipeline_id != p2.pipeline_id

    def test_plan_steps_match_template(self, planner):
        plan = planner.plan(self.OBJECTIVE)
        ids = [s.id for s in plan.steps]
        assert ids == ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"]

    def test_plan_constraints_loaded(self, planner):
        plan = planner.plan(self.OBJECTIVE)
        assert plan.constraints.max_llm_calls == 2
        assert plan.constraints.min_auc_threshold == 0.75

    def test_plan_metadata_contains_objective(self, planner):
        plan = planner.plan(self.OBJECTIVE)
        assert plan.metadata["objective"] == self.OBJECTIVE

    def test_plan_metadata_contains_template(self, planner):
        plan = planner.plan(self.OBJECTIVE)
        assert plan.metadata["template"] == "tabular_classification_v1"

    def test_event_published(self, planner, captured):
        planner.plan(self.OBJECTIVE)
        assert len(captured) == 1

    def test_event_type(self, planner, captured):
        planner.plan(self.OBJECTIVE)
        assert captured[0].type == "planner.plan_created"

    def test_event_source(self, planner, captured):
        planner.plan(self.OBJECTIVE)
        assert captured[0].source == "planner"

    def test_event_payload_pipeline_id_matches_plan(self, planner, captured):
        plan = planner.plan(self.OBJECTIVE)
        assert captured[0].payload["pipeline_id"] == plan.pipeline_id

    def test_event_payload_contains_steps(self, planner, captured):
        planner.plan(self.OBJECTIVE)
        assert captured[0].payload["steps"] == [
            "load_data", "profile", "clean", "train_baseline", "evaluate", "report"
        ]

    def test_event_payload_contains_constraints(self, planner, captured):
        planner.plan(self.OBJECTIVE)
        assert captured[0].payload["constraints"]["max_llm_calls"] == 2
        assert captured[0].payload["constraints"]["min_auc_threshold"] == 0.75


# ── Scenario 2 : objective outside the catalogue ──────────────────────────────

class TestOutOfCatalogueObjective:
    OBJECTIVE = "Generate a time series forecast for energy consumption"

    def test_raises_planner_exception(self, planner):
        with pytest.raises(PlannerException):
            planner.plan(self.OBJECTIVE)

    def test_error_message_mentions_objective(self, planner):
        with pytest.raises(PlannerException, match="time series forecast"):
            planner.plan(self.OBJECTIVE)

    def test_error_message_lists_available_templates(self, planner):
        with pytest.raises(PlannerException, match="tabular_classification_v1"):
            planner.plan(self.OBJECTIVE)

    def test_no_event_published_on_failure(self, planner, captured):
        with pytest.raises(PlannerException):
            planner.plan(self.OBJECTIVE)
        assert captured == []


# ── Scenario 3 : poorly formulated objective ─────────────────────────────────

class TestPoorlyFormulatedObjective:

    def test_empty_string_raises(self, planner):
        with pytest.raises(PlannerException):
            planner.plan("")

    def test_blank_string_raises(self, planner):
        with pytest.raises(PlannerException):
            planner.plan("   ")

    def test_empty_error_message_is_explicit(self, planner):
        with pytest.raises(PlannerException, match="empty or blank"):
            planner.plan("")

    def test_gibberish_raises(self, planner):
        with pytest.raises(PlannerException):
            planner.plan("xkzqwp flrbt vnn")

    def test_gibberish_error_mentions_refine(self, planner):
        with pytest.raises(PlannerException, match="Refine"):
            planner.plan("xkzqwp flrbt vnn")

    def test_no_event_on_gibberish(self, planner, captured):
        with pytest.raises(PlannerException):
            planner.plan("xkzqwp flrbt vnn")
        assert captured == []

    def test_punctuation_only_raises(self, planner):
        with pytest.raises(PlannerException):
            planner.plan("??? !!!")

    def test_case_insensitive_match(self, planner):
        """'CLASSIFICATION' in uppercase must still resolve to a template."""
        plan = planner.plan("CLASSIFICATION on tabular data")
        assert isinstance(plan, Plan)

    def test_keyword_in_mixed_case(self, planner):
        plan = planner.plan("I need a Tabular Classification pipeline")
        assert plan.metadata["template"] == "tabular_classification_v1"


# ── Bus injection ─────────────────────────────────────────────────────────────

def test_planner_uses_injected_bus():
    mock_bus = MagicMock(spec=EventBus)
    planner = Planner(bus=mock_bus)
    planner.plan("tabular classification")
    mock_bus.publish.assert_called_once()
    event_arg = mock_bus.publish.call_args[0][0]
    assert event_arg.type == "planner.plan_created"


def test_planner_accepts_custom_templates_dir(tmp_path, bus):
    """Planner with an empty templates dir raises for any objective."""
    (tmp_path / "templates").mkdir()
    planner = Planner(bus=bus, templates_dir=tmp_path / "templates")
    with pytest.raises(PlannerException):
        planner.plan("classification")
