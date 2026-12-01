"""
Génère le dataset « rattrapable » de l'acte 2 : deux cercles concentriques
(make_circles). La frontière est purement non linéaire :

  • un modèle LINÉAIRE (LogisticRegression, la baseline de l'acte 2) plafonne
    à AUC ~0.47 → ÉCHEC sous le seuil 0.75 ;
  • une action du catalogue — xgboost_model, mappée sur HistGradientBoosting —
    capture la structure circulaire et monte à AUC ~0.98 → SUCCÈS.

Objectif : que la trace montre FAIL → suggestion appliquée → PASS.
Colonne cible : "Churn" (Yes/No), ce qu'attend SklearnAdapter.

Usage :
  python runs/act2/make_dataset.py                       # seed 11, 800 lignes, runs/act2/data.csv
  python runs/act2/make_dataset.py --seed 1 --n-rows 1000 --out runs/seed_check/c1/data.csv

Sans argument, le CSV produit est identique octet pour octet à l'historique.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles

DEFAULT_SEED = 11
DEFAULT_N_ROWS = 800
DEFAULT_OUT = "runs/act2/data.csv"

# Le hold-out stratifié de SklearnAdapter réserve 25 % au test et exige au moins
# 10 exemples par classe dans ce test (MIN_TEST_PER_CLASS). Une classe de k
# exemples en reçoit environ 0,25·k au test : il faut donc k >= 10 / 0,25 = 40,
# soit au moins 2 × 40 = 80 lignes (make_circles répartit les classes à moitié).
MIN_PER_CLASS = 40
MIN_ROWS = 2 * MIN_PER_CLASS
MAX_SEED = 2**32 - 1


def build_frame(n: int = DEFAULT_N_ROWS, noise: float = 0.15,
                seed: int = DEFAULT_SEED) -> pd.DataFrame:
    X, y = make_circles(n_samples=n, noise=noise, factor=0.5, random_state=seed)

    return pd.DataFrame({
        # Deux signaux continus formant des cercles concentriques (non linéaire).
        "UsageIndex": X[:, 0].round(4),
        "EngagementScore": X[:, 1].round(4),
        "Churn": np.where(y == 1, "Yes", "No"),
    })


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def make_circles_dataset(path: Path, n: int = DEFAULT_N_ROWS, noise: float = 0.15,
                         seed: int = DEFAULT_SEED) -> Path:
    return _write(build_frame(n=n, noise=noise, seed=seed), path)


class _Parser(argparse.ArgumentParser):
    """Toute valeur invalide (type compris) sort en code 1, comme les contrôles métier."""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(1, f"erreur : {message}\n")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = _Parser(
        description="Génère le CSV « cercles concentriques » de l'acte 2 (cible binaire 'Churn').",
    )
    p.add_argument("out_pos", nargs="?", metavar="OUT",
                   help="chemin du CSV (forme historique, équivalente à --out)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"graine du générateur, entier dans [0, {MAX_SEED}] (défaut : {DEFAULT_SEED})")
    p.add_argument("--n-rows", type=int, default=DEFAULT_N_ROWS,
                   help=f"nombre de lignes, au moins {MIN_ROWS} (défaut : {DEFAULT_N_ROWS})")
    p.add_argument("--out", default=None,
                   help=f"chemin du CSV produit (défaut : {DEFAULT_OUT})")
    args = p.parse_args(argv)
    if args.out_pos is not None and args.out is not None and args.out_pos != args.out:
        p.error("chemin de sortie donné deux fois (OUT et --out) avec des valeurs différentes")
    args.out = Path(args.out or args.out_pos or DEFAULT_OUT)
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not 0 <= args.seed <= MAX_SEED:
        print(f"erreur : --seed doit être un entier dans [0, {MAX_SEED}] (reçu : {args.seed})",
              file=sys.stderr)
        return 1
    if args.n_rows <= 0:
        print(f"erreur : --n-rows doit être un entier strictement positif (reçu : {args.n_rows})",
              file=sys.stderr)
        return 1
    if args.n_rows < MIN_ROWS:
        print(f"erreur : --n-rows={args.n_rows} est trop petit ; minimum {MIN_ROWS} lignes "
              f"({MIN_PER_CLASS} par classe, pour garantir au moins 10 exemples par classe "
              f"dans le test stratifié de 25 %). Aucun fichier écrit.", file=sys.stderr)
        return 1

    # Validation sur le DataFrame en mémoire AVANT toute écriture.
    df = build_frame(n=args.n_rows, seed=args.seed)
    counts = df["Churn"].value_counts().to_dict()
    if len(counts) < 2 or min(counts.values()) < MIN_PER_CLASS:
        print(f"erreur : répartition des classes insuffisante pour seed={args.seed}, "
              f"n-rows={args.n_rows} : {counts} ; il faut au moins {MIN_PER_CLASS} exemples "
              f"par classe (10 au test stratifié de 25 %). Augmentez --n-rows. "
              f"Aucun fichier écrit.", file=sys.stderr)
        return 1

    p = _write(df, args.out)
    df = pd.read_csv(p)
    rate = (df["Churn"] == "Yes").mean()
    print(f"CSV ecrit : {p}")
    print(f"Seed      : {args.seed}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    print(f"Taux Churn=Yes : {rate:.3f}  (cercles concentriques, baseline lineaire ~0.47)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
