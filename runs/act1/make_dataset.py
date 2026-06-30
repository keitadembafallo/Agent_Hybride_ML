"""
Génère un CSV de classification binaire avec un signal réel (AUC attendue > 0.8).
Colonne cible : "Churn" — exactement ce qu'attend SklearnAdapter (main.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make_dataset(path: Path, n: int = 800, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)

    # Variable latente de risque : combinaison linéaire bruitée -> proba de churn.
    # On construit d'abord des features, puis le churn EN FONCTION des features
    # pour garantir un vrai signal séparable.
    tenure = rng.integers(1, 72, n)               # ancienneté (mois)
    monthly = rng.uniform(20, 120, n)             # charges mensuelles
    support_tickets = rng.poisson(2.0, n)         # tickets support ouverts

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n,
                           p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])

    contract_risk = np.select(
        [contract == "Month-to-month", contract == "One year"],
        [1.6, 0.4], default=-0.8,
    )
    internet_risk = np.select(
        [internet == "Fiber optic", internet == "DSL"],
        [0.9, 0.1], default=-0.5,
    )

    # Logit : tenure faible + charges élevées + tickets + contrat court => churn
    logit = (
        -2.0
        - 0.045 * (tenure - 36)        # plus l'ancienneté est faible, plus le risque monte
        + 0.030 * (monthly - 70)       # charges élevées => risque
        + 0.45 * support_tickets       # tickets support => risque
        + 1.0 * contract_risk
        + 0.7 * internet_risk
        + rng.normal(0, 0.6, n)        # bruit modéré : signal fort mais pas parfait
    )
    proba = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, n) < proba).astype(int)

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
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/act1/data.csv")
    p = make_dataset(out)
    df = pd.read_csv(p)
    rate = (df["Churn"] == "Yes").mean()
    print(f"CSV ecrit : {p}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    print(f"Taux Churn=Yes : {rate:.3f}")
