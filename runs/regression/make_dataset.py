"""
Génère un CSV de RÉGRESSION (cible numérique continue) avec un signal réel.
Colonne cible : "Montant" — dépense mensuelle d'un client (en euros), expliquée
par son revenu, son ancienneté, son activité, son canal et sa région.

À lancer avec le template de régression, sélectionné par un mot-clé explicite :
  python main.py "régression cible Montant" \
      --data runs/regression/data.csv --store-dir runs/regression

Usage :
  python runs/regression/make_dataset.py                 # seed 7, 800 lignes, runs/regression/data.csv
  python runs/regression/make_dataset.py --seed 1 --n-rows 300 --out runs/seed_check/r1/data.csv

Mêmes règles que les générateurs act1/act2/multiclass : même graine → mêmes
octets ; toute valeur invalide sort en code 1 sans écrire de fichier.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 7
DEFAULT_N_ROWS = 800
DEFAULT_OUT = "runs/regression/data.csv"
TARGET = "Montant"

# Le template de régression exige au moins 50 lignes (CV à 5 plis) et ignore le
# hold-out si le test de 25 % compte moins de 30 lignes : 120 lignes garantissent
# un hold-out mesuré.
MIN_ROWS = 120
MAX_SEED = 2**32 - 1


def build_frame(n: int = DEFAULT_N_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    income = rng.normal(3000, 900, n).clip(800, 9000)       # revenu mensuel
    tenure = rng.integers(1, 120, n)                        # ancienneté (mois)
    visits = rng.poisson(6.0, n)                            # visites / mois
    channel = rng.choice(["Agence", "Web", "Telephone"], n, p=[0.30, 0.50, 0.20])
    region = rng.choice(["Nord", "Sud", "Est", "Ouest"], n)  # sans effet (bruit)

    channel_effect = np.select([channel == "Agence", channel == "Web"], [60.0, 15.0], default=-20.0)
    # Montant : linéaire en revenu et visites, légèrement non linéaire en
    # ancienneté (saturation), plus un bruit modéré.
    amount = (
        80.0
        + 0.045 * income
        + 9.0 * visits
        + 35.0 * np.log1p(tenure)
        + channel_effect
        + rng.normal(0, 25.0, n)
    )

    return pd.DataFrame({
        "Revenu": income.round(2),
        "Anciennete": tenure,
        "Visites": visits,
        "Canal": channel,
        "Region": region,
        TARGET: amount.round(2),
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
    p = _Parser(description=f"Génère un CSV de régression (cible continue '{TARGET}').")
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
              "(au moins 30 lignes dans le test de 25 % pour un hold-out mesuré). "
              "Aucun fichier écrit.", file=sys.stderr)
        return 1

    df = build_frame(n=args.n_rows, seed=args.seed)
    p = _write(df, args.out)
    df = pd.read_csv(p)
    print(f"CSV ecrit : {p}")
    print(f"Seed      : {args.seed}")
    print(f"Lignes    : {len(df)}  |  Colonnes : {list(df.columns)}")
    y = df[TARGET]
    print(f"{TARGET}   : min={y.min():.2f}  max={y.max():.2f}  moyenne={y.mean():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
