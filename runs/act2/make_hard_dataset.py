"""
Génère un CSV de classification binaire VOLONTAIREMENT difficile :
signal faible, classes mal séparées -> AUC attendue ~0.55-0.65.
Colonne cible : "Churn" (ce qu'attend SklearnAdapter).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make_hard_dataset(path: Path, n: int = 800, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)

    # Cible quasi aléatoire, à peine corrélée aux features.
    churn = rng.integers(0, 2, size=n)

    tenure = rng.integers(1, 72, n)
    monthly = rng.uniform(20, 120, n)
    support_tickets = rng.poisson(2.0, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)

    # Signal TRES faible : coefficients minuscules + bruit énorme.
    # -> les features ne séparent presque pas les classes.
    weak_signal = (
        0.010 * (tenure - 36)
        + 0.004 * (monthly - 70)
        + 0.05 * support_tickets
        + rng.normal(0, 3.0, n)        # bruit dominant
    )
    # On mélange : 80% aléatoire pur, 20% influencé par le signal faible.
    flip = rng.uniform(0, 1, n) < 0.20
    churn = np.where(flip, (weak_signal > np.median(weak_signal)).astype(int), churn)

    df = pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": monthly.round(2),
        "SupportTickets": support_tickets,
        "Contract": contract,
        "InternetService": internet,
        "Churn": np.where(churn == 1, "Yes", "No"),
    })

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/act2/data.csv")
    p = make_hard_dataset(out)
    df = pd.read_csv(p)
    rate = (df["Churn"] == "Yes").mean()
    print(f"CSV ecrit : {p}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    print(f"Taux Churn=Yes : {rate:.3f}  (cible quasi equilibree, signal faible)")
