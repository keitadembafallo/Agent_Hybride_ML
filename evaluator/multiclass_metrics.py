"""Multi-class classification metrics (pure functions, no bus, no I/O).

Shared by the Evaluator (authoritative CV decision) and the sklearn adapter
(per-model CV ranking and the single hold-out measurement), so both compute the
same numbers.  The binary path never calls this module.

Decision metric: one-vs-rest macro AUC.  Each class is scored "this class vs the
rest" and the per-class AUCs are averaged with equal weight, so 0.5 is still the
chance level and the template threshold (0.75) and usability floor (0.6) keep
their meaning.  Complements: macro F1 on the arg-max prediction and multi-class
log-loss.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, log_loss, roc_auc_score

AUC_METRIC = "roc_auc_ovr_macro"


def multiclass_metrics(y_true, y_pred_proba) -> dict:
    """Return ``{auc, f1, log_loss, auc_per_class}`` for encoded labels 0..K-1.

    ``y_pred_proba`` is an (n, K) matrix whose column k is P(class k).
    ``auc_per_class`` is a list indexed by the encoded class code.
    """
    y = np.asarray(y_true, dtype=int)
    proba = np.asarray(y_pred_proba, dtype=float)
    n_classes = proba.shape[1]
    labels = list(range(n_classes))
    auc = float(roc_auc_score(
        y, proba, multi_class="ovr", average="macro", labels=labels
    ))
    per_class = [float(roc_auc_score(y == k, proba[:, k])) for k in labels]
    f1 = float(f1_score(
        y, proba.argmax(axis=1), average="macro", labels=labels, zero_division=0
    ))
    # Boosters return float32 rows whose sum drifts from 1 by ~1e-7; sklearn's
    # log_loss warns on that.  Renormalise for the log-loss only (the AUC uses
    # the raw scores, so the ranking is untouched).
    ll = float(log_loss(y, proba / proba.sum(axis=1, keepdims=True), labels=labels))
    return {"auc": auc, "f1": f1, "log_loss": ll, "auc_per_class": per_class}


def per_class_by_label(per_class: list[float], target_classes: dict | None) -> dict:
    """Map a per-code AUC list to ``{label: auc}`` using the LabelEncoder mapping."""
    by_code = {int(code): str(label) for label, code in (target_classes or {}).items()}
    return {by_code.get(k, str(k)): auc for k, auc in enumerate(per_class)}


def weak_classes(auc_by_label: dict | None, floor: float) -> list[dict]:
    """Classes whose one-vs-rest AUC is strictly below ``floor``."""
    return [
        {"classe": label, "auc": auc}
        for label, auc in (auc_by_label or {}).items()
        if auc is not None and auc < floor
    ]
