"""Score new clients with a model exported by IGNIS (read-only, standalone).

Usage:
    python predict.py --model runs/export_check/model.joblib --input client.json
    python predict.py --model runs/export_check/model.joblib --input clients.csv

The model card (``model_card.json``) must sit next to ``model.joblib``: it
provides the expected columns, the positive-class label and the run verdict.
The SHA-256 of the model file is checked against the card before predicting.

SECURITY: a ``.joblib`` file is a pickle. Loading it can execute arbitrary code.
Only open files you produced yourself (or that come from a fully trusted source).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn

UNEXPLOITABLE_WARNING = "modèle non exploitable : ne pas utiliser pour décider."


def _err(msg: str) -> None:
    print(f"[ERR] {msg}", file=sys.stderr)


def _warn(msg: str) -> None:
    print(f"[AVERTISSEMENT] {msg}", file=sys.stderr)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_card(model_path: Path) -> dict | None:
    card_path = model_path.parent / "model_card.json"
    if not card_path.exists():
        _err(
            f"Carte de modèle introuvable : {card_path}. "
            "Le fichier model_card.json doit être dans le même dossier que "
            "le modèle exporté."
        )
        return None
    try:
        return json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _err(f"Carte de modèle illisible ({card_path}) : {exc}")
        return None


def _print_status(card: dict) -> None:
    verdict = card.get("verdict", "INCONNU")
    reason = card.get("reason", "—")
    recommendation = card.get("recommendation", "—")
    auc_cv = card.get("auc_cv")
    auc_test = card.get("auc_test")
    print("Statut du modèle")
    print(f"  Verdict         : {verdict}")
    print(f"  Reason          : {reason}")
    print(f"  Recommandation  : {recommendation}")
    print(f"  AUC CV          : {'non mesurée' if auc_cv is None else f'{auc_cv:.4f}'}")
    print(
        "  AUC test        : "
        + ("non mesurée (hold-out ignoré)" if auc_test is None else f"{auc_test:.4f}")
    )
    if verdict in ("PASS_WITH_RESERVE", "FAIL") or recommendation == "non_exploitable":
        _warn(UNEXPLOITABLE_WARNING)
    # Cards written before objective parsing have no objective_resolution.
    threshold_warning = (card.get("objective_resolution") or {}).get("threshold_warning")
    if threshold_warning:
        _warn(threshold_warning)
    print(flush=True)


def _read_input(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        _err(f"Fichier d'entrée introuvable : {path}")
        return None
    try:
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload if isinstance(payload, list) else [payload]
            if not rows:
                _err(f"Entrée vide : {path}")
                return None
            if not all(isinstance(row, dict) for row in rows):
                _err(
                    "Entrée JSON invalide : attendu un objet client ou une "
                    "liste d'objets client."
                )
                return None
            frame = pd.DataFrame(rows)
        else:
            _err(
                f"Extension non prise en charge : {path.suffix or '(aucune)'} "
                "(attendu .json ou .csv)."
            )
            return None
    except (OSError, ValueError) as exc:
        _err(f"Entrée illisible ({path}) : {exc}")
        return None
    if frame.empty:
        _err(f"Entrée vide : {path}")
        return None
    return frame


def _class_labels(card: dict) -> tuple[str, str]:
    """Return (positive_label, negative_label) from the card's mapping."""
    positive = card.get("positive_class")
    mapping = card.get("target_classes") or {}
    negative = next((label for label, code in mapping.items() if code == 0), None)
    if positive is None:
        positive = next((label for label, code in mapping.items() if code == 1), "1")
    return str(positive), str(negative if negative is not None else "0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="predict.py",
        description=(
            "Score clients with a model exported by IGNIS. The model card next "
            "to the .joblib file supplies the expected columns, the positive "
            "class and the run verdict."
        ),
        epilog=(
            "SECURITY: a .joblib file is a pickle; loading it can execute "
            "arbitrary code. Only open .joblib files you produced yourself or "
            "that come from a fully trusted source."
        ),
    )
    parser.add_argument("--model", required=True, metavar="PATH",
                        help="Exported model.joblib (model_card.json alongside)")
    parser.add_argument("--input", required=True, metavar="PATH",
                        help="JSON (one client or a list) or CSV file to score")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.exists():
        _err(f"Modèle introuvable : {model_path}")
        return 1

    card = _load_card(model_path)
    if card is None:
        return 1

    expected_hash = card.get("model_sha256")
    if not expected_hash:
        _err("La carte ne contient pas model_sha256 : intégrité non vérifiable.")
        return 1
    actual_hash = _sha256(model_path)
    if actual_hash != expected_hash:
        _err(
            "SHA-256 du modèle différent de celui de la carte : "
            f"attendu {expected_hash}, obtenu {actual_hash}. "
            "Aucune prédiction effectuée."
        )
        return 1

    card_version = card.get("sklearn_version")
    if card_version and card_version != sklearn.__version__:
        _warn(
            f"scikit-learn installé ({sklearn.__version__}) différent de la "
            f"version d'entraînement ({card_version}) : comportement non garanti."
        )

    _print_status(card)

    feature_columns = card.get("feature_columns") or []
    expected = [column["name"] for column in feature_columns]
    if not expected:
        _err("La carte ne décrit aucune colonne d'entrée (feature_columns vide).")
        return 1

    frame = _read_input(Path(args.input))
    if frame is None:
        return 1

    missing = [name for name in expected if name not in frame.columns]
    if missing:
        _err(
            f"Colonnes manquantes : {missing}. "
            f"Colonnes attendues : {expected}."
        )
        return 1
    extra = [name for name in frame.columns if name not in expected]
    if extra:
        _warn(f"Colonnes ignorées (non attendues par le modèle) : {extra}")

    features = frame.loc[:, expected]
    positive_label, negative_label = _class_labels(card)

    try:
        model = joblib.load(model_path)
        probabilities = model.predict_proba(features)[:, 1]
    except Exception as exc:  # ill-typed values, incompatible artifact, ...
        _err(f"Prédiction impossible : {type(exc).__name__}: {exc}")
        return 1

    multiple = len(probabilities) > 1
    for index, probability in enumerate(probabilities, start=1):
        label = positive_label if probability >= 0.5 else negative_label
        prefix = f"ligne {index} : " if multiple else ""
        print(f"{prefix}P({positive_label}) = {probability:.2f} → {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
