from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

_TEMPLATES_DIR = Path(__file__).parent / "templates"

_REQUIRED_TOP_KEYS = {"name", "steps", "constraints"}
_REQUIRED_STEP_KEYS = {"id", "tool", "action"}
_REQUIRED_CONSTRAINT_KEYS = {"max_llm_calls", "min_auc_threshold"}


class TemplateError(ValueError):
    """Raised when a pipeline template is missing or structurally invalid."""


@dataclass
class PipelineStep:
    id: str
    tool: str
    action: str
    extra: dict = field(default_factory=dict)


@dataclass
class PipelineConstraints:
    max_llm_calls: int
    min_auc_threshold: float


@dataclass
class PipelineTemplate:
    name: str
    steps: list[PipelineStep]
    constraints: PipelineConstraints


def _validate_and_parse(raw: dict, source: str) -> PipelineTemplate:
    missing_top = _REQUIRED_TOP_KEYS - raw.keys()
    if missing_top:
        raise TemplateError(f"{source}: missing top-level keys: {missing_top}")

    if not isinstance(raw["steps"], list) or not raw["steps"]:
        raise TemplateError(f"{source}: 'steps' must be a non-empty list")

    steps: list[PipelineStep] = []
    for i, step in enumerate(raw["steps"]):
        missing_step = _REQUIRED_STEP_KEYS - step.keys()
        if missing_step:
            raise TemplateError(f"{source}: step[{i}] missing keys: {missing_step}")
        extra = {k: v for k, v in step.items() if k not in _REQUIRED_STEP_KEYS}
        steps.append(PipelineStep(id=step["id"], tool=step["tool"], action=step["action"], extra=extra))

    ids = [s.id for s in steps]
    if len(ids) != len(set(ids)):
        duplicates = {sid for sid in ids if ids.count(sid) > 1}
        raise TemplateError(f"{source}: duplicate step ids: {duplicates}")

    constraints_raw = raw["constraints"]
    missing_c = _REQUIRED_CONSTRAINT_KEYS - constraints_raw.keys()
    if missing_c:
        raise TemplateError(f"{source}: 'constraints' missing keys: {missing_c}")

    max_llm = constraints_raw["max_llm_calls"]
    min_auc = constraints_raw["min_auc_threshold"]

    if not isinstance(max_llm, int) or max_llm < 0:
        raise TemplateError(f"{source}: 'max_llm_calls' must be a non-negative integer")
    if not isinstance(min_auc, (int, float)) or not (0.0 <= min_auc <= 1.0):
        raise TemplateError(f"{source}: 'min_auc_threshold' must be a float in [0, 1]")

    return PipelineTemplate(
        name=raw["name"],
        steps=steps,
        constraints=PipelineConstraints(max_llm_calls=max_llm, min_auc_threshold=float(min_auc)),
    )


def load_template(name: str, templates_dir: Path | str = _TEMPLATES_DIR) -> PipelineTemplate:
    """Load and validate a pipeline template by name (without .yaml extension)."""
    templates_dir = Path(templates_dir)
    path = templates_dir / f"{name}.yaml"
    if not path.exists():
        available = [p.stem for p in templates_dir.glob("*.yaml")]
        raise TemplateError(f"Template '{name}' not found. Available: {available}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise TemplateError(f"{path}: expected a YAML mapping at the top level")

    return _validate_and_parse(raw, source=str(path))


def list_templates(templates_dir: Path | str = _TEMPLATES_DIR) -> list[Path]:
    """Return paths of all available templates, sorted by name."""
    return sorted(Path(templates_dir).glob("*.yaml"), key=lambda p: p.stem)
