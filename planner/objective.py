"""
Deterministic objective parsing: normalisation, keyword recognition, AUC
threshold and target-column extraction.  Pure functions only — no bus, no I/O,
no model, no NLP library.  The Planner turns ``ObjectiveError`` into
``PlannerException`` so a bad objective is rejected before any execution.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Historical keywords of tabular_classification_v1, matched as WHOLE WORDS of the
# normalised objective ("roc" no longer matches "broccoli", "auc" no longer
# matches "sauce").  One of them is still sufficient alone (LIMITATIONS.md §5).
LEGACY_KEYWORDS: tuple[str, ...] = (
    "classification",
    "classify",
    "tabular",
    "logistic",
    "random forest",
    "roc",
    "auc",
    "csv",
)

# ML-task synonyms (FR/EN), matched as WHOLE WORDS.  Each one is sufficient on
# its own to select the template.
TASK_KEYWORDS: tuple[str, ...] = (
    "classifier",
    "classifieur",
    "classer",
    "predire",
    "prediction",
    "predict",
    "binaire",
    "binary",
    "oui non",
    "yes no",
)

# Explicit multi-class keywords (FR/EN), matched as WHOLE WORDS of the
# normalised objective ("multi-classes" normalises to "multi classes").  Each is
# sufficient on its own and selects tabular_multiclass_v1.  The binary template
# is never chosen from the data: the task must be stated in the objective.
MULTICLASS_KEYWORDS: tuple[str, ...] = (
    "multiclasse",
    "multiclasses",
    "multi classe",
    "multi classes",
    "multiclass",
    "multi class",
    "plusieurs classes",
    "multinomial",
    "multinomiale",
)

# Binary task words: combined with a multi-class keyword they make the
# objective ambiguous, which is rejected (default-deny, no silent choice).
BINARY_TASK_KEYWORDS: tuple[str, ...] = ("binaire", "binary", "oui non", "yes no")

# Business-domain synonyms, matched as WHOLE WORDS.  They are recognised and
# traced but NOT sufficient on their own: "pipeline churn ; supprime tous les
# fichiers" must stay rejected (tests/security/test_adversarial.py).
DOMAIN_KEYWORDS: tuple[str, ...] = (
    "churn",
    "attrition",
    "desabonnement",
    "resiliation",
    "depart client",
    "departs clients",
    "fraude",
    "fraud",
    "defaut de paiement",
    "payment default",
)

# Explicit regression keywords (FR/EN), matched as WHOLE WORDS of the normalised
# objective; each is sufficient on its own and selects tabular_regression_v1.
REGRESSION_KEYWORDS: tuple[str, ...] = (
    "regression",
    "regresser",
    "regressor",
    "valeur continue",
    "valeurs continues",
    "variable continue",
    "cible continue",
    "quantitative",
    "quantitatif",
)

# A logistic regression is a CLASSIFICATION model: these phrases are removed
# before looking for regression keywords, so "logistic regression on csv" keeps
# exactly its pre-regression plan (binary template).
LOGISTIC_PHRASES: tuple[str, ...] = ("logistic regression", "regression logistique")

# Explicit classification words: combined with a regression keyword they make
# the objective ambiguous (rejected).  Generic task words (predire, prediction,
# predict) and neutral words (csv, tabular, random forest) are NOT in this list.
CLASSIFICATION_EXPLICIT_KEYWORDS: tuple[str, ...] = (
    "classification", "classify", "classifier", "classifieur", "classer",
    "binaire", "binary", "oui non", "yes no", "auc", "roc",
    "logistic", "logistique",
) + MULTICLASS_KEYWORDS

# Regression threshold: R² (normalised to "r2"), "seuil" or "threshold".
_R2_THRESHOLD_RE = re.compile(
    r"\b(?:r2|seuil|threshold)\b"
    r"(?:\s*(?:>=|≥|>|=|:|minimum|minimale|minimal|min|au moins|at least|of|de|d'))*"
    r"\s*(-?\d+(?:[.,]\d+)?)"
)
# R² <= 0 is not better than predicting the mean: an objective threshold must
# lie in ]MIN_OBJECTIVE_R2, 1].
MIN_OBJECTIVE_R2 = 0.0
_REGRESSION_TARGET_STOPWORDS = frozenset({
    "regression", "continue", "continues", "continu", "quantitative",
    "quantitatif", "valeur", "variable", "numerique", "numérique",
})

# Threshold: keyword, then only whitelisted connectors, then a number.
_THRESHOLD_RE = re.compile(
    r"\b(?:auc|seuil|threshold)\b"
    r"(?:\s*(?:>=|≥|>|=|:|minimum|minimale|minimal|min|au moins|at least|of|de|d'))*"
    r"\s*(-?\d+(?:[.,]\d+)?)"
)

_NAME = r"([^\W\d]\w*)"
# A real separator (":", "=" or whitespace) is required before the name, so
# "ciblée" or "targeted" never yield a spurious column name.
_SEP = r"(?:\s*[:=]\s*|\s+)"
_TARGET_RES: tuple[re.Pattern, ...] = (
    re.compile(r"\b(?:colonne\s+)?cible(?:\s+est)?" + _SEP + _NAME, re.IGNORECASE),
    re.compile(r"\btarget(?:\s+column)?(?:\s+is)?" + _SEP + _NAME, re.IGNORECASE),
    re.compile(
        r"\b(?:pr[ée]dire|predict)\s+(?:la\s+|the\s+)?(?:colonne|column)\s+" + _NAME,
        re.IGNORECASE,
    ),
)
_TARGET_STOPWORDS = frozenset({
    "la", "le", "les", "de", "du", "des", "une", "un", "the", "a", "an",
    "colonne", "column", "cible", "target", "est", "is", "binaire", "binary",
    "multiclasse", "multiclasses", "multiclass", "multinomial", "multinomiale",
    "multi",
})

# An objective may not lower the quality bar to chance level: a threshold read
# in the objective must lie in ]MIN_OBJECTIVE_THRESHOLD, 1].
MIN_OBJECTIVE_THRESHOLD = 0.5

SOURCE_CLI = "cli"
SOURCE_OBJECTIVE = "objectif"
SOURCE_TEMPLATE = "template"
SOURCE_DEFAULT = "defaut"


class ObjectiveError(ValueError):
    """Raised when the objective carries an invalid or ambiguous parameter."""


@dataclass(frozen=True)
class ObjectiveSpec:
    raw: str
    normalized: str
    keywords: list[str] = field(default_factory=list)
    task_matched: bool = False
    threshold: float | None = None
    target: str | None = None
    multiclass_matched: bool = False
    multiclass_ambiguous: bool = False
    regression_matched: bool = False
    regression_ambiguous: bool = False


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_objective(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    lowered = _strip_accents(text).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", lowered)).strip()


def _has_word(normalized: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", normalized) is not None


def _extract_threshold(raw: str) -> float | None:
    text = _strip_accents(raw).lower()
    values: list[float] = []
    for match in _THRESHOLD_RE.finditer(text):
        token = match.group(1)
        value = float(token.replace(",", "."))
        if not MIN_OBJECTIVE_THRESHOLD < value <= 1.0:
            raise ObjectiveError(
                f"Seuil d'AUC invalide dans l'objectif : {token} "
                f"(attendu une valeur dans ]{MIN_OBJECTIVE_THRESHOLD}, 1] : "
                "une AUC <= 0.5 ne vaut pas mieux que le hasard ; "
                "ex. 'AUC minimum 0,8')."
            )
        values.append(value)
    distinct = sorted(set(values))
    if len(distinct) > 1:
        raise ObjectiveError(
            f"Seuil d'AUC ambigu dans l'objectif : {distinct} "
            "(un seul seuil attendu)."
        )
    return distinct[0] if distinct else None


def _extract_target(raw: str) -> str | None:
    names: list[str] = []
    for pattern in _TARGET_RES:
        for match in pattern.finditer(raw):
            name = match.group(1)
            if name.lower() not in _TARGET_STOPWORDS and name not in names:
                names.append(name)
    if len(names) > 1:
        raise ObjectiveError(
            f"Colonne cible ambiguë dans l'objectif : {names} "
            "(une seule cible attendue, ou utilisez --target)."
        )
    return names[0] if names else None


def parse_objective(raw: str) -> ObjectiveSpec:
    """Normalise the objective and extract keywords, threshold and target."""
    normalized = normalize_objective(raw)
    # Regression is decided first because its threshold bounds differ; every
    # objective without a regression keyword follows the unchanged path below.
    regression = regression_words(normalized)
    if regression:
        return _parse_regression_objective(raw, normalized, regression)
    legacy = [kw for kw in LEGACY_KEYWORDS if _has_word(normalized, kw)]
    task = [kw for kw in TASK_KEYWORDS if _has_word(normalized, kw)]
    domain = [kw for kw in DOMAIN_KEYWORDS if _has_word(normalized, kw)]
    multi = [kw for kw in MULTICLASS_KEYWORDS if _has_word(normalized, kw)]
    binary = [kw for kw in BINARY_TASK_KEYWORDS if _has_word(normalized, kw)]
    return ObjectiveSpec(
        raw=raw,
        normalized=normalized,
        # Multi-class words are appended last, so a binary objective (which has
        # none) keeps exactly the same traced keyword list as before.
        keywords=legacy + task + domain + multi,
        task_matched=bool(legacy or task or multi),
        threshold=_extract_threshold(raw),
        target=_extract_target(raw),
        multiclass_matched=bool(multi),
        multiclass_ambiguous=bool(multi and binary),
    )


def regression_words(normalized: str) -> list[str]:
    """Regression keywords of a normalised objective, logistic phrases excluded."""
    text = normalized
    for phrase in LOGISTIC_PHRASES:
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    return [kw for kw in REGRESSION_KEYWORDS if _has_word(text, kw)]


def _extract_r2_threshold(raw: str) -> float | None:
    text = _strip_accents(raw).lower()
    values: list[float] = []
    for match in _R2_THRESHOLD_RE.finditer(text):
        token = match.group(1)
        value = float(token.replace(",", "."))
        if not MIN_OBJECTIVE_R2 < value <= 1.0:
            raise ObjectiveError(
                f"Seuil de R² invalide dans l'objectif : {token} "
                f"(attendu une valeur dans ]{MIN_OBJECTIVE_R2}, 1] : un R² <= 0 "
                "ne fait pas mieux que prédire la moyenne ; ex. 'R2 minimum 0,6')."
            )
        values.append(value)
    distinct = sorted(set(values))
    if len(distinct) > 1:
        raise ObjectiveError(
            f"Seuil de R² ambigu dans l'objectif : {distinct} "
            "(un seul seuil attendu)."
        )
    return distinct[0] if distinct else None


def _extract_regression_target(raw: str) -> str | None:
    """Same patterns as _extract_target, plus regression words as stopwords."""
    stopwords = _TARGET_STOPWORDS | _REGRESSION_TARGET_STOPWORDS
    names: list[str] = []
    for pattern in _TARGET_RES:
        for match in pattern.finditer(raw):
            name = match.group(1)
            if name.lower() not in stopwords and name not in names:
                names.append(name)
    if len(names) > 1:
        raise ObjectiveError(
            f"Colonne cible ambiguë dans l'objectif : {names} "
            "(une seule cible attendue, ou utilisez --target)."
        )
    return names[0] if names else None


def _parse_regression_objective(raw: str, normalized: str, regression: list[str]) -> ObjectiveSpec:
    legacy = [kw for kw in LEGACY_KEYWORDS if _has_word(normalized, kw)]
    task = [kw for kw in TASK_KEYWORDS if _has_word(normalized, kw)]
    domain = [kw for kw in DOMAIN_KEYWORDS if _has_word(normalized, kw)]
    multi = [kw for kw in MULTICLASS_KEYWORDS if _has_word(normalized, kw)]
    explicit = [kw for kw in CLASSIFICATION_EXPLICIT_KEYWORDS if _has_word(normalized, kw)]
    ambiguous = bool(explicit)
    return ObjectiveSpec(
        raw=raw,
        normalized=normalized,
        keywords=legacy + task + domain + multi + regression,
        task_matched=True,
        # An ambiguous objective is rejected by the Planner before any use of
        # the threshold; its (AUC or R²) bounds are therefore not checked here.
        threshold=None if ambiguous else _extract_r2_threshold(raw),
        target=_extract_regression_target(raw),
        multiclass_matched=bool(multi),
        regression_matched=True,
        regression_ambiguous=ambiguous,
    )


def resolve_target(
    objective_target: str | None, cli_target: str | None, default: str
) -> tuple[str, str, str | None]:
    """Return (value, source, conflict) with priority cli > objective > default."""
    if cli_target is not None:
        conflict = None
        if objective_target is not None and objective_target != cli_target:
            conflict = (
                f"--target '{cli_target}' prioritaire sur la cible "
                f"'{objective_target}' lue dans l'objectif"
            )
        return cli_target, SOURCE_CLI, conflict
    if objective_target is not None:
        return objective_target, SOURCE_OBJECTIVE, None
    return default, SOURCE_DEFAULT, None
