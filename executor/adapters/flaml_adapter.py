"""FLAML comme *exécuteur* sous la gouvernance PEEM (recommandation n°2 :
« absorber plutôt qu'affronter »).

Idée. Les moteurs AutoML concurrents ne sont pas des rivaux : ce sont des
**composants** qu'IGNIS orchestre sous sa propre gouvernance. Cet adaptateur fait
de FLAML le *moteur d'entraînement* du même pipeline PEEM — l'Evaluator valide
toujours le plan, l'EventBus trace toujours, la Memory persiste toujours. Seule
l'étape ``train`` change : au lieu d'entraîner une liste fixe de modèles sklearn,
on lance la recherche FLAML et on retient son meilleur estimateur.

Réutilisation maximale. On **hérite** de ``SklearnAdapter`` et on n'override que
``_train`` :
  • tout le prétraitement (``impute_and_encode`` + enrichissements validés)
    reste identique — FLAML profite donc des mêmes transformations ;
  • ``_cross_validate`` inchangé produit l'AUC OOF (5-fold, seed figé) sur
    l'estimateur choisi par FLAML → chiffre **comparable** à la baseline sklearn
    et au benchmark existant.

Déterminisme. La recherche est bornée par **nombre d'itérations** (``max_iter``),
PAS par temps horloge : la sélection ne dépend donc pas de la vitesse de la
machine, cohérent avec la thèse de reproductibilité d'IGNIS. Seed figé (42).
"""

from __future__ import annotations

from typing import Any

from sklearn.base import clone

from executor.adapters.sklearn_adapter import SklearnAdapter, SklearnAdapterError

# Estimateurs FLAML autorisés — catalogue FERMÉ, dans l'esprit défaut-deny
# d'IGNIS : la recherche reste bornée à des modèles connus et in-stack.
_FLAML_ESTIMATORS = ["lgbm", "xgboost", "rf", "extra_tree", "lrl1"]
_DEFAULT_MAX_ITER = 20
_SEED = 42


class FLAMLAdapter(SklearnAdapter):
    """Adaptateur PEEM dont l'étape ``train`` délègue à la recherche FLAML.

    Contrat identique à ``SklearnAdapter.run_pipeline`` (mêmes actions, même dict
    de résultat) : c'est un **drop-in** — l'Executor n'a pas à changer, les tools
    du template restent ``pandas``/``sklearn``/``memory``.
    """

    def __init__(
        self,
        target_col: str = "target",
        cv_folds: int = 5,
        max_iter: int = _DEFAULT_MAX_ITER,
    ) -> None:
        super().__init__(target_col=target_col, cv_folds=cv_folds)
        self._max_iter = max_iter

    def _train(self, extra: dict) -> None:
        # Multi-class is not wired for FLAML (metric roc_auc is binary; the CLI
        # never selects this adapter).  Refuse explicitly rather than search on
        # a wrong metric.
        if self._ctx.get("_task") == "multiclass":
            raise SklearnAdapterError(
                "FLAMLAdapter supports binary classification only; use the "
                "sklearn adapter for the multi-class template."
            )
        if self._ctx.get("_task") == "regression":
            raise SklearnAdapterError(
                "FLAMLAdapter supports binary classification only; use the "
                "sklearn adapter for the regression template."
            )
        # Import local : FLAML est une dépendance optionnelle (comme les boosters).
        try:
            from flaml import AutoML
        except ImportError as exc:  # pragma: no cover - dépend de l'install
            raise SklearnAdapterError(
                "FLAMLAdapter requires the 'flaml' package (pip install flaml)."
            ) from exc

        # FLAML searches on a train-only transformed view.  The inherited
        # ``_cross_validate`` still wraps its selected estimator in a fresh
        # preprocessor Pipeline, so the reported CV AUC remains fold-isolated.
        X_raw = self._ctx["_X_train"]
        y = self._ctx["_y_train"]
        preprocessor = clone(self._ctx["_preprocessor"])
        X = preprocessor.fit_transform(X_raw, y)
        # Compatibility-only diagnostic value used by the optional FLAML tests;
        # it is never consumed by the sklearn CV or final hold-out path.
        self._ctx["_X"] = X
        self._ctx["_y"] = y

        automl = AutoML()
        automl.fit(
            X, y,
            task="classification",
            metric="roc_auc",
            estimator_list=_FLAML_ESTIMATORS,
            max_iter=self._max_iter,   # borne PAR ITÉRATIONS → déterministe
            time_budget=-1,            # pas de borne horloge (non reproductible)
            seed=_SEED,
            eval_method="cv",
            n_splits=self._cv_folds,
            verbose=0,
            early_stop=True,
        )

        best = self._extract_estimator(automl)
        # Nom lisible portant le modèle choisi par la recherche (ex. FLAML[lgbm]).
        name = f"FLAML[{automl.best_estimator}]"
        # _cross_validate (hérité) clone cet estimateur et produit l'AUC OOF
        # 5-fold comparable — aucune évaluation ad hoc, aucun contournement.
        self._ctx["_models"] = {name: best}
        self._ctx["_flaml_best_config"] = dict(automl.best_config or {})

    @staticmethod
    def _extract_estimator(automl: Any) -> Any:
        """Récupère l'estimateur sklearn-compatible sous-jacent, clonable par
        ``sklearn.clone`` (donc utilisable tel quel dans ``cross_val_predict``)."""
        model = getattr(automl, "model", None)
        if model is None:
            raise SklearnAdapterError("FLAML found no model (empty search).")
        # FLAML enveloppe l'estimateur : .estimator expose le sklearn brut.
        estimator = getattr(model, "estimator", model)
        return estimator
