"""
Génère un CSV de classification MULTI-CLASSES (3 classes) avec un signal réel.
Colonne cible : "Categorie" ∈ {Basique, Confort, Premium} — l'offre souscrite par
un client, expliquée par son revenu, son âge, son activité et son canal.

À lancer avec le template multi-classes, sélectionné par un mot-clé explicite :
  python main.py "classification multiclasse cible Categorie" \
      --data runs/multiclass/data.csv --store-dir runs/multiclass

Usage :
  python runs/multiclass/make_dataset.py                 # seed 7, 900 lignes, runs/multiclass/data.csv
  python runs/multiclass/make_dataset.py --seed 1 --n-rows 600 --out runs/seed_check/m1/data.csv

Mêmes règles que les générateurs act1/act2 : sans argument, le CSV produit est
déterministe (même graine → mêmes octets) ; toute valeur invalide sort en code 1
sans écrire de fichier.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 7
DEFAULT_N_ROWS = 900
DEFAULT_OUT = "runs/multiclass/data.csv"
TARGET = "Categorie"
CLASSES = ("Basique", "Confort", "Premium")

# Le hold-out stratifié de SklearnAdapter réserve 25 % au test et exige au moins
# 10 exemples par classe dans ce test (MIN_TEST_PER_CLASS). Une classe de k
# exemples en reçoit environ 0,25·k au test : il faut donc k >= 40, soit au moins
# 3 × 40 = 120 lignes pour 3 classes.
MIN_PER_CLASS = 40
MIN_ROWS = len(CLASSES) * MIN_PER_CLASS
MAX_SEED = 2**32 - 1


def build_frame(n: int = DEFAULT_N_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    income = rng.normal(3000, 900, n).clip(800, 9000)      # revenu mensuel
    age = rng.integers(18, 80, n)                          # âge
    monthly_orders = rng.poisson(3.0, n)                   # commandes / mois
    channel = rng.choice(["Agence", "Web", "Telephone"], n, p=[0.30, 0.50, 0.20])
    region = rng.choice(["Nord", "Sud", "Est", "Ouest"], n)  # sans effet (bruit)

    channel_premium = np.select(
        [channel == "Agence", channel == "Web"], [0.8, 0.0], default=-0.4,
    )

    # Un score latent par classe (logits multinomiaux) ; Basique sert de référence.
    logit_basique = np.zeros(n)
    logit_confort = (
        0.3
        + 0.0020 * (income - 3000)
        + 0.70 * (monthly_orders - 3)
        + rng.normal(0, 0.4, n)
    )
    logit_premium = (
        -0.6
        + 0.0040 * (income - 3000)
        + 0.06 * (age - 45)
        + 2.0 * channel_premium
        + rng.normal(0, 0.4, n)
    )
    logits = np.column_stack([logit_basique, logit_confort, logit_premium])
    proba = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba /= proba.sum(axis=1, keepdims=True)
    # Tirage par inversion de la fonction de répartition (déterministe pour la graine).
    u = rng.uniform(0, 1, n)[:, None]
    codes = (u > proba.cumsum(axis=1)).sum(axis=1).clip(0, len(CLASSES) - 1)

    return pd.DataFrame({
        "Revenu": income.round(2),
        "Age": age,
        "CommandesMois": monthly_orders,
        "Canal": channel,
        "Region": region,
        TARGET: np.array(CLASSES)[codes],
    })


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def make_dataset(path: Path, n: int = DEFAULT_N_ROWS, seed: int = DEFAULT_SEED) -> Path:
    return _write(build_frame(n=n, seed=seed), path)


class _Parser(argparse.ArgumentParser):
    """Toute valeur invalide (type compris) sort en code 1, comme les contrôles métier."""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(1, f"erreur : {message}\n")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = _Parser(
        description=(
            f"Génère un CSV multi-classes (cible '{TARGET}' : "
            f"{', '.join(CLASSES)})."
        ),
    )
    p.add_argument("out_pos", nargs="?", metavar="OUT",
                   help="chemin du CSV (forme courte, équivalente à --out)")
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
              f"({MIN_PER_CLASS} par classe × {len(CLASSES)} classes, pour garantir au moins "
              f"10 exemples par classe dans le test stratifié de 25 %). Aucun fichier écrit.",
              file=sys.stderr)
        return 1

    # Validation sur le DataFrame en mémoire AVANT toute écriture : la répartition
    # des classes dépend de la graine.
    df = build_frame(n=args.n_rows, seed=args.seed)
    counts = {c: int((df[TARGET] == c).sum()) for c in CLASSES}
    if min(counts.values()) < MIN_PER_CLASS:
        print(f"erreur : répartition des classes insuffisante pour seed={args.seed}, "
              f"n-rows={args.n_rows} : {counts} ; il faut au moins {MIN_PER_CLASS} exemples "
              f"par classe (10 au test stratifié de 25 %). Augmentez --n-rows. "
              f"Aucun fichier écrit.", file=sys.stderr)
        return 1

    p = _write(df, args.out)
    df = pd.read_csv(p)
    print(f"CSV ecrit : {p}")
    print(f"Seed      : {args.seed}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    print("Classes   : " + ", ".join(
        f"{c}={(df[TARGET] == c).mean():.3f}" for c in CLASSES
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
