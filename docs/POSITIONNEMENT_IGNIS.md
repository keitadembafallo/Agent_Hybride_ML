# Positionnement stratégique d'IGNIS — le narratif défendable

> **But de ce document.** Transformer le rapport comparatif
> ([`COMPARAISON_AGENTS_IA.md`](COMPARAISON_AGENTS_IA.md)) en un argumentaire de
> soutenance **prêt à l'emploi** : pour chaque force d'IGNIS, on relie (a) la
> **preuve issue de la littérature** (problème que l'état de l'art peine à
> résoudre) à (b) **l'endroit exact du code** où IGNIS y répond. C'est la
> recommandation n°3 du rapport : *« capitaliser sur le narratif validé par la
> recherche »*.

---

## 1. La thèse en une phrase

> Tous les agents de création de modèles de l'état de l'art 2024-2026 font du
> **LLM le décideur central** (code libre, recherche arborescente, multi-agents).
> **IGNIS fait l'inverse** : décision **déterministe à ~90 %**, LLM **borné,
> catalogué et validé**, appelé uniquement en secours.

Ce n'est pas une variante — c'est un choix d'architecture **opposé**. Et la
recherche la plus récente (VeriGuard, BudgetMLAgent) **converge vers cette
direction** sans qu'aucun produit ne l'incarne encore de bout en bout : IGNIS
occupe la **« case blanche »** « agent qui décide × déterministe + borné +
auditable + garde-fou natif ».

---

## 2. Les quatre piliers défendables (preuve → implémentation)

Chaque pilier suit le même schéma : **ce que la recherche établit** →
**comment IGNIS y répond dans le code**.

### Pilier 1 — Déterminisme / reproductibilité  *(le point le plus fort)*

**Preuve (littérature).** La non-reproductibilité des agents LLM est
empiriquement établie :
- **τ-bench** : des agents à ~60 % en pass@1 tombent **sous 25 %** en pass^8
  (8 essais identiques) — ~60 % de chute *(arXiv 2406.12045)*.
- Même en **décodage glouton** (temp=0, seed fixe), jusqu'à **15 %** de variation
  d'exactitude, écart meilleur/pire cas jusqu'à **70 %** *(arXiv 2408.04667)* ;
  le seul **choix du backend d'inférence** décale les scores jusqu'à 16,6 points.
- Conséquence citée : les agents LLM **échouent au rejeu d'audit** — mêmes
  entrées, décision non reproductible.

**Réponse IGNIS (code).**
- Le chemin nominal est **déterministe à 0 appel LLM** : `main.run_pipeline`
  (Planner → Evaluator → Executor → Evaluator).
- Seeds figés partout où une graine existe : `SklearnAdapter` (`random_state=42`,
  `StratifiedKFold(shuffle=True, random_state=42)`), et les **vrais boosters
  configurés mono-thread déterministe** (`n_jobs=1`, `deterministic=True` /
  `force_row_wise=True` pour LightGBM, `tree_method="hist"` pour XGBoost).
- La trace est **rejouable à l'identique** : `memory/replay.py` reconstruit la
  décision depuis le journal d'événements append-only.

→ *Là où la recherche qualifie le rejeu d'audit de « non résolu », IGNIS le tient
par conception.*

### Pilier 2 — Coût borné

**Preuve (littérature).** **BudgetMLAgent** part du constat que les systèmes LLM
mono-agent pour l'ingénierie ML *« reposent sur des modèles larges et coûteux
comme GPT-4 »* et propose de **borner le coût** *(arXiv 2411.07464)*. Le coût est
donc une **douleur documentée**, pas un détail.

**Réponse IGNIS (code).**
- Budget d'appels **dur** : `LLMClient.remaining_calls()`, plafond
  `max_llm_calls` porté par le template (`tabular_classification_v1.yaml`), lu et
  respecté dans `main.run_correction_loop`.
- ~90 % des décisions se prennent à **0 appel** ; le LLM n'est sollicité que si
  `AUC < seuil ET budget > 0`.

→ *Le coût borné n'est pas un argument marketing : c'est une réponse directe à un
problème que la littérature nomme explicitement.*

### Pilier 3 — Garde-fou natif avant action

**Preuve (littérature).** **VeriGuard** traite le LLM comme un *planificateur
NON FIABLE* dont les propositions doivent être **médiées par des politiques
explicites avant exécution** *(arXiv 2510.05156)*. C'est l'état de l'art
**émergent** (papier, 2025).

**Réponse IGNIS (code).**
- L'`Evaluator` est un **défaut-deny** : toute suggestion LLM est filtrée contre
  le **catalogue fermé** (`llm/suggestion_catalog.json`) par
  `ResponseValidator.validate_llm_suggestions` ; les rejets sont tracés
  (`llm.suggestions_rejected`).
- Le **plan enrichi repasse par `evaluator.validate_plan`** avant tout
  ré-entraînement (`run_correction_loop`) — l'Evaluator n'est **jamais**
  contourné, y compris dans le benchmark.

→ *Le garde-fou d'IGNIS n'est pas naïf : c'est la direction que prend l'état de
l'art, déjà opérationnelle ici.*

### Pilier 4 — Auditabilité / rejeu de décision

**Preuve (littérature).** Aucun des agents étudiés (AIDE, AutoML-Agent,
ML-Master, MLE-STAR, R&D-Agent…) n'expose un **replay de décision** comparable ;
le constat cité est qu'ils **ne rejouent pas** leurs décisions à l'identique.

**Réponse IGNIS (code).**
- Journal **append-only** : `memory/event_store.py` (events.jsonl), tous les
  événements PEEM persistés.
- `memory/replay.py` **distingue défaillance technique et statut métier** et
  restitue la cause en clair — diagnostic d'incident quasi instantané
  (cf. `scripts/run_validation.py`, métrique « diagnostic via replay »).

→ *Différenciateur peu contesté : les concurrents ne l'ont pas.*

---

## 3. Tableau de positionnement (synthèse)

| Dimension | Agents LLM (AIDE, AutoML-Agent, ML-Master, MLE-STAR, R&D-Agent…) | **IGNIS** |
|---|:---:|:---:|
| Rôle du LLM | Décideur central (code libre) | **Borné, catalogué, validé** |
| Architecture | Arbre / multi-agent | **PEEM déterministe** |
| Coût | Élevé, reconnu comme problème | **Borné par conception** |
| Déterminisme / reproductibilité | Faible (prouvé) | **Fort** |
| Garde-fou avant action | Manque reconnu (VeriGuard émergent) | **Natif (Evaluator)** |
| Auditabilité / rejeu décision | Quasi absente | **Native (event-sourcing)** |
| Qualité modèle (benchmark public) | ✅ chiffrée | ✅ **désormais chiffrée (voir §4)** |
| Périmètre | Full-pipeline, multimodal | Tabulaire (binaire, multi-classes, régression), trois templates |

---

## 4. La faiblesse n°1 est refermée : IGNIS a un chiffre public

Le rapport pointait une faiblesse **critique** : *« aucune validation publique,
zéro score MLE-bench / Kaggle / AutoML Benchmark »*. **C'est corrigé.**

`scripts/run_openml_benchmark.py` mesure IGNIS sur un **sous-ensemble binaire de
l'AutoML Benchmark d'OpenML / OpenML-CC18** (AUC, 5-fold CV, seeds figés,
best-model-by-AUC), en passant par le **pipeline PEEM complet** — le plan boosté
est **re-validé par l'Evaluator** avant exécution.

**Dernière mesure (mode `boosted`, vrais xgboost + lightgbm, 10 datasets) :**

| Indicateur | Valeur |
|---|---|
| AUC moyenne | **≈ 0,894** |
| AUC médiane | **≈ 0,934** |
| Étendue | 0,751 (blood-transfusion) → 1,000 (banknote) |
| PASS au seuil 0,75 | **10 / 10** |
| Modèles gagnants | LR ×4, RandomForest ×3, **LightGBM ×2, XGBoost ×1** |

Résultats détaillés reproductibles : `runs/benchmark/openml_results_boosted.json`.

> **Nuance en notre faveur (à garder pour la soutenance).** Même l'état de l'art
> a un plafond bas : le meilleur montage (o1-preview + AIDE) n'atteint le bronze
> Kaggle que dans ~16,9 % des compétitions. « Le LLM décide tout » ne garantit
> donc pas la qualité — tandis qu'IGNIS produit un chiffre honnête, borné et
> **rejouable**.

---

## 5. Recommandation n°2 « absorber » : déjà amorcée

Le rapport recommandait de **faire des moteurs concurrents des composants** plutôt
que des rivaux. C'est amorcé :

- **FLAML comme exécuteur sous gouvernance PEEM** — `executor/adapters/flaml_adapter.py`.
  Drop-in de `SklearnAdapter` : même contrat, même flux, l'Evaluator valide
  toujours le plan. Recherche **bornée par itérations** (déterministe, seed 42),
  AUC OOF comparable. Benchmark : `python scripts/run_openml_benchmark.py --executor flaml`.
- **Fallback LLM code-gen borné sous l'Evaluator** — `evaluator/code_guard.py`
  (politique statique défaut-deny, style VeriGuard) + `llm/codegen_fallback.py`
  (bac à sable d'exécution + trace). Le code LLM est **médié par une politique
  explicite avant exécution** : import système, `eval`, évasion dunder → refusés.
  Démonstration : `python scripts/demo_codegen_fallback.py`. *(câblé + mocké tant
  qu'aucune clé API n'est fournie — cf. §6.)*

## 6. Ce qu'il reste à assumer (honnêteté de soutenance)

Le narratif est fort mais borné — l'assumer **renforce** la crédibilité :
- **Périmètre étroit** : tabulaire, trois templates (binaire, multi-classes,
  régression), choix par mot-clé explicite. C'est
  une **posture de sécurité** (défaut-deny), pas un oubli — étendre = ajouter des
  templates, sans toucher au moteur.
- **Fallback code-gen mocké** : l'architecture (garde-fou + bac à sable + trace)
  est réelle et testée, mais le LLM est mocké — brancher un vrai client se réduit
  à implémenter `generate_code`.
- **Coût réel encore non mesuré** : le coût LLM reste une estimation mock tant
  qu'aucune clé API n'est fournie (cf. [`LIMITATIONS.md`](../LIMITATIONS.md) §2).

---

## 7. Le pitch de 30 secondes

> *« Les agents ML de l'état de l'art délèguent toute la décision au LLM — et la
> recherche prouve que ça les rend non reproductibles, coûteux et inauditables.
> IGNIS prend le contre-pied : décision déterministe à 90 %, LLM borné et validé
> en secours, chaque décision rejouable depuis un journal append-only. Ce que
> VeriGuard et BudgetMLAgent proposent en papier, IGNIS le fait tourner — avec un
> chiffre public à l'appui : AUC médiane 0,93 sur un sous-ensemble de l'AutoML
> Benchmark d'OpenML. »*

---

*Sources détaillées et statut de vérification : voir la section 8 de
[`COMPARAISON_AGENTS_IA.md`](COMPARAISON_AGENTS_IA.md).*
