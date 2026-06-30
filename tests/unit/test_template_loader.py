import pytest
import yaml
from pathlib import Path

from planner.template_loader import (
    TemplateError,
    PipelineTemplate,
    PipelineStep,
    PipelineConstraints,
    load_template,
    list_templates,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def write_yaml(directory: Path, name: str, data: dict) -> Path:
    path = directory / f"{name}.yaml"
    with path.open("w") as f:
        yaml.dump(data, f)
    return path


def valid_raw() -> dict:
    return {
        "name": "test_pipeline",
        "steps": [
            {"id": "load", "tool": "pandas", "action": "read_csv"},
            {"id": "train", "tool": "sklearn", "action": "train", "models": ["LR"]},
        ],
        "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
    }


@pytest.fixture
def tdir(tmp_path):
    """Empty templates directory."""
    d = tmp_path / "templates"
    d.mkdir()
    return d


@pytest.fixture
def tdir_with_valid(tdir):
    write_yaml(tdir, "test_pipeline", valid_raw())
    return tdir


# ── load_template: happy path ────────────────────────────────────────────────

def test_load_returns_pipeline_template(tdir_with_valid):
    result = load_template("test_pipeline", tdir_with_valid)
    assert isinstance(result, PipelineTemplate)


def test_load_name(tdir_with_valid):
    result = load_template("test_pipeline", tdir_with_valid)
    assert result.name == "test_pipeline"


def test_load_steps_count(tdir_with_valid):
    result = load_template("test_pipeline", tdir_with_valid)
    assert len(result.steps) == 2


def test_load_step_fields(tdir_with_valid):
    step = load_template("test_pipeline", tdir_with_valid).steps[0]
    assert isinstance(step, PipelineStep)
    assert step.id == "load"
    assert step.tool == "pandas"
    assert step.action == "read_csv"


def test_load_step_extra_fields(tdir_with_valid):
    step = load_template("test_pipeline", tdir_with_valid).steps[1]
    assert step.extra == {"models": ["LR"]}


def test_load_step_no_extra(tdir_with_valid):
    step = load_template("test_pipeline", tdir_with_valid).steps[0]
    assert step.extra == {}


def test_load_constraints(tdir_with_valid):
    c = load_template("test_pipeline", tdir_with_valid).constraints
    assert isinstance(c, PipelineConstraints)
    assert c.max_llm_calls == 2
    assert c.min_auc_threshold == 0.75


def test_load_actual_template_file():
    """Load the real tabular_classification_v1.yaml from the repo."""
    result = load_template("tabular_classification_v1")
    assert result.name == "tabular_classification_v1"
    assert len(result.steps) == 6
    step_ids = [s.id for s in result.steps]
    assert step_ids == ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"]
    assert result.constraints.max_llm_calls == 2
    assert result.constraints.min_auc_threshold == 0.75


def test_load_train_baseline_extra(tdir):
    raw = valid_raw()
    raw["steps"][1]["models"] = ["LogisticRegression", "RandomForest"]
    write_yaml(tdir, "p", raw)
    step = load_template("p", tdir).steps[1]
    assert step.extra["models"] == ["LogisticRegression", "RandomForest"]


# ── load_template: file not found ────────────────────────────────────────────

def test_load_missing_template_raises(tdir):
    with pytest.raises(TemplateError, match="not found"):
        load_template("nonexistent", tdir)


def test_load_missing_lists_available(tdir):
    write_yaml(tdir, "existing", valid_raw())
    with pytest.raises(TemplateError, match="existing"):
        load_template("nonexistent", tdir)


# ── load_template: validation errors ─────────────────────────────────────────

def test_missing_top_level_key_raises(tdir):
    raw = valid_raw()
    del raw["constraints"]
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="constraints"):
        load_template("bad", tdir)


def test_empty_steps_raises(tdir):
    raw = valid_raw()
    raw["steps"] = []
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="steps"):
        load_template("bad", tdir)


def test_steps_not_list_raises(tdir):
    raw = valid_raw()
    raw["steps"] = "not a list"
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError):
        load_template("bad", tdir)


def test_step_missing_required_key_raises(tdir):
    raw = valid_raw()
    del raw["steps"][0]["action"]
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="action"):
        load_template("bad", tdir)


def test_duplicate_step_ids_raises(tdir):
    raw = valid_raw()
    raw["steps"][1]["id"] = "load"  # duplicate
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="duplicate"):
        load_template("bad", tdir)


def test_missing_constraint_key_raises(tdir):
    raw = valid_raw()
    del raw["constraints"]["min_auc_threshold"]
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="min_auc_threshold"):
        load_template("bad", tdir)


def test_negative_max_llm_calls_raises(tdir):
    raw = valid_raw()
    raw["constraints"]["max_llm_calls"] = -1
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="max_llm_calls"):
        load_template("bad", tdir)


def test_auc_out_of_range_raises(tdir):
    raw = valid_raw()
    raw["constraints"]["min_auc_threshold"] = 1.5
    write_yaml(tdir, "bad", raw)
    with pytest.raises(TemplateError, match="min_auc_threshold"):
        load_template("bad", tdir)


def test_auc_zero_is_valid(tdir):
    raw = valid_raw()
    raw["constraints"]["min_auc_threshold"] = 0.0
    write_yaml(tdir, "ok", raw)
    result = load_template("ok", tdir)
    assert result.constraints.min_auc_threshold == 0.0


def test_max_llm_calls_zero_is_valid(tdir):
    raw = valid_raw()
    raw["constraints"]["max_llm_calls"] = 0
    write_yaml(tdir, "ok", raw)
    result = load_template("ok", tdir)
    assert result.constraints.max_llm_calls == 0


def test_non_yaml_mapping_raises(tdir):
    path = tdir / "bad.yaml"
    path.write_text("- just\n- a\n- list\n")
    with pytest.raises(TemplateError):
        load_template("bad", tdir)


# ── list_templates ────────────────────────────────────────────────────────────

def test_list_templates_empty_dir(tdir):
    assert list_templates(tdir) == []


def test_list_templates_returns_paths(tdir):
    write_yaml(tdir, "alpha", valid_raw())
    write_yaml(tdir, "beta", valid_raw())
    names = [p.stem for p in list_templates(tdir)]
    assert sorted(names) == ["alpha", "beta"]
