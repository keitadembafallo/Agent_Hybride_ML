"""
Génère le dataset « rattrapable » de l'acte 2 : deux cercles concentriques
(make_circles). La frontière est purement non linéaire :

  • un modèle LINÉAIRE (LogisticRegression, la baseline de l'acte 2) plafonne
    à AUC ~0.47 → ÉCHEC sous le seuil 0.75 ;
  • une action du catalogue — xgboost_model, mappée sur HistGradientBoosting —
    capture la structure circulaire et monte à AUC ~0.98 → SUCCÈS.

Objectif : que la trace montre FAIL → suggestion appliquée → PASS.
Colonne cible : "Churn" (Yes/No), ce qu'attend SklearnAdapter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles


def make_circles_dataset(path: Path, n: int = 800, noise: float = 0.15,
                         seed: int = 11) -> Path:
    X, y = make_circles(n_samples=n, noise=noise, factor=0.5, random_state=seed)

    df = pd.DataFrame({
        # Deux signaux continus formant des cercles concentriques (non linéaire).
        "UsageIndex": X[:, 0].round(4),
        "EngagementScore": X[:, 1].round(4),
        "Churn": np.where(y == 1, "Yes", "No"),
    })

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/act2/data.csv")
    p = make_circles_dataset(out)
    df = pd.read_csv(p)
    rate = (df["Churn"] == "Yes").mean()
    print(f"CSV ecrit : {p}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    print(f"Taux Churn=Yes : {rate:.3f}  (cercles concentriques, baseline lineaire ~0.47)")
