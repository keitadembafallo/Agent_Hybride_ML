# IGNIS vs agents IA de création de modèles — rapport comparatif

> **Date** : 9 juillet 2026
> **Méthode** : recherche approfondie multi-agents (fan-out de 5 angles → 23 sources →
> 113 affirmations extraites → 25 mises en vérification adversariale à 3 votes).
> **Résultat de vérification** : 9 affirmations **confirmées 3-0**, 0 réfutée, 16 non
> revérifiées (l'étape de vérification/synthèse a été interrompue par une limite de
> session). Les affirmations non revérifiées sont **signalées** ci-dessous et
> accompagnées de leur citation source ; à traiter comme « sourcé, à reconfirmer ».
> La synthèse finale a été rédigée manuellement à partir du matériel vérifié.
>
> **État au 2026-12-03** : le périmètre compte désormais trois templates
> (binaire, multi-classes, régression) et un benchmark public existe
> (`docs/BENCHMARK_IGNIS.md`) ; le texte ci-dessous reflète la date du rapport.

---

## 1. Résumé exécutif

Tous les agents de création de modèles de l'état de l'art 2024-2026 partagent **la même
philosophie, opposée à celle d'IGNIS** : le **LLM est le décideur central** qui génère
et itère du code libre (souvent via une recherche arborescente et/ou plusieurs agents
spécialisés). IGNIS fait l'inverse : LLM **borné**, actions **cataloguées**, décision
**déterministe à ~90 %**.

Le point capital que la recherche établit : **les faiblesses reconnues et chiffrées de
ces agents (non-déterminisme, coût, absence de garde-fous, échec au rejeu d'audit) sont
exactement les axes qu'IGNIS traite par conception.** Ta thèse n'est donc pas
marginale — elle répond à des problèmes documentés dans la littérature.

**Mais** : ces agents ont des **scores publics** (MLE-bench, Kaggle) et IGNIS **n'en a
aucun**. Sur la qualité brute des modèles produits, tu es non mesuré et ton périmètre
(classification tabulaire, mono-template) est très étroit face à des agents full-pipeline
multimodaux.

---

## 2. Le paysage concurrent (agents « LLM-as-ML-engineer »)

| Agent | Architecture | Rôle du LLM | Score public notable |
|-------|-------------|-------------|----------------------|
| **AIDE** (Weco) | Recherche arborescente dans l'espace du code | LLM génère/débogue/benchmark le code, autonome | ✅ **4× plus de médailles** que le meilleur agent linéaire (OpenHands) sur MLE-bench |
| **AutoML-Agent** (ICML-25) | **Multi-agent** LLM, sous-tâches en parallèle | LLM décideur central, code libre guidé par vérification | Full-pipeline, de la donnée au déploiement |
| **R&D-Agent** (Microsoft) | Framework découplé formalisant le processus MLE | LLM = pilote central du pipeline | ⚠️ 35,1 % any-medal MLE-bench *(non revérifié)* |
| **ML-Master** | Recherche arborescente (type MCTS) + mémoire | Modèles de raisonnement (DeepSeek-R1/o1) pilotent | ✅ **29,3 %** medal rate moyen MLE-bench |
| **Data Interpreter** (MetaGPT) | Agent LLM, planification hiérarchique | LLM génère le code end-to-end | ⚠️ InfiAgent-DABench 75,9→94,9 % *(non revérifié)* |
| **MLE-STAR** (Google) | **Multi-agent** (retriever, ablation, coder, debugger…) | LLM génère/raffine du code libre | ⚠️ MLE-bench Lite : 64 % médailles (Gemini-2.5-Pro) *(non revérifié)* |
| **AutoMind** | Recherche arborescente + base de connaissances experte | LLM raisonne, ancré sur une KB | ⚠️ dépasse **39,9 %** des humains MLE-bench *(non revérifié)* |
| **IGNIS** *(toi)* | **PEEM déterministe** (Planner→Evaluator→Executor→Memory) | **Borné** : secours validé, actions cataloguées | ❌ **aucun** |

---

## 3. Analyse axe par axe

### Axe 1 — Architecture et rôle du LLM  →  **différenciation nette, vérifiée**

- **AutoML-Agent** est un *framework multi-agents* où des agents LLM spécialisés
  collaborent en parallèle ; le LLM est le **décideur central** via génération de code
  libre guidée par vérification, **pas un catalogue d'actions**. *(confirmé 3-0)*
- **AIDE** fait une *recherche arborescente dans l'espace du code* : chaque script Python
  est un nœud, les patchs LLM créent des enfants, la métrique élague. *(confirmé 3-0)*
- **ML-Master** est piloté par des modèles de raisonnement avec arbre + exploration
  parallèle. *(confirmé 3-0)*
- **R&D-Agent** formalise le processus MLE avec le LLM comme **pilote central**.
  *(confirmé 3-0)*

→ **Verdict** : IGNIS est structurellement seul. Là où tous délèguent la décision au LLM
(code libre, arbre, multi-agent), IGNIS la garde déterministe et **borne** le LLM à un
catalogue validé. C'est un choix d'architecture *opposé*, pas une variante.

### Axe 2 — Coût et efficacité  →  **différenciateur réel**

La littérature reconnaît explicitement le coût comme problème : **BudgetMLAgent** part du
constat que les systèmes LLM mono-agent pour l'ingénierie ML *« reposent sur des modèles
larges et coûteux comme GPT-4 »* et propose de **borner le coût** — ce qu'IGNIS fait par
conception (≤ N appels, ~90 % de décisions à 0 appel). *(sourcé, arXiv 2411.07464)*

→ **Verdict** : ton coût borné n'est pas un argument marketing, c'est une réponse à une
douleur documentée. Différenciateur **réel**.

### Axe 3 — Déterminisme / reproductibilité  →  **ton point le plus fort, prouvé**

La non-reproductibilité des agents LLM est **empiriquement établie** :

- **τ-bench** : des agents à ~60 % en pass@1 tombent **sous 25 %** en pass^8 (8 essais
  identiques tous réussis) — ~60 % de chute. *(sourcé, arXiv 2406.12045)*
- Même en **décodage glouton (temp=0, seed fixe)**, les sorties varient : jusqu'à **15 %**
  de variation d'exactitude, écart meilleur/pire cas jusqu'à **70 %**. *(sourcé,
  arXiv 2408.04667)*
- Le **choix du backend d'inférence seul** décale les scores jusqu'à **16,6 points**.
- Les agents LLM **échouent au rejeu d'audit réglementaire** : mêmes entrées, décision
  non reproductible.

→ **Verdict** : IGNIS (déterministe + replay reconstruisant fidèlement la trace) répond
frontalement à un problème que la recherche qualifie de non résolu. **Avantage fort.**

### Axe 4 — Garde-fous / validation avant action  →  **état de l'art émergent, tu y es déjà**

**VeriGuard** traite le LLM comme un *planificateur NON FIABLE* dont les propositions
doivent être médiées par des **politiques explicites** avant exécution. *(sourcé,
arXiv 2510.05156)* C'est **exactement** la fonction de ton Evaluator (défaut-deny,
filtrage contre catalogue). La recherche 2025-2026 converge vers ton design.

→ **Verdict** : ton garde-fou n'est pas naïf — c'est la direction que prend l'état de
l'art. Avantage conceptuel.

### Axe 5 — Auditabilité / event-sourcing  →  **avantage peu contesté**

Aucun des agents étudiés n'expose un **replay de décision** comparable. Au contraire, le
constat cité est que les agents LLM **ne rejouent pas leurs décisions** à l'identique.
Ton journal d'événements append-only + replay (distinguant défaillance technique et statut
métier) est un atout que les concurrents n'ont pas.

→ **Verdict** : différenciateur défendable.

### Axe 6 — Performance / qualité des modèles  →  **ta faiblesse n°1**

Les concurrents ont des **chiffres publics** ; IGNIS n'en a **aucun** :

- AIDE : **4× plus de médailles** que le meilleur agent linéaire sur MLE-bench.
  *(confirmé 3-0)*
- ML-Master : **29,3 %** de medal rate moyen. *(confirmé 3-0)*
- AutoMind : dépasse **39,9 %** des participants humains *(non revérifié)*.
- MLE-STAR : **64 %** de médailles sur MLE-bench Lite (Gemini-2.5-Pro) *(non revérifié)*.

**Nuance importante en ta faveur** : même l'état de l'art a un **plafond absolu bas** — le
meilleur montage (o1-preview + AIDE) n'atteint le bronze Kaggle que dans **16,9 %** des
compétitions *(non revérifié)*. Donc « le LLM décide tout » ne garantit pas la qualité.
Mais cela ne compense pas ton absence totale de mesure.

→ **Verdict** : **faiblesse critique**. Sans un score sur un benchmark public (MLE-bench,
AutoML Benchmark d'OpenML), tu es incomparable — et donc invisible dans ce paysage.

### Axe 7 — Périmètre  →  **étroit**

Les concurrents visent le **full-pipeline**, souvent multimodal, sur des tâches Kaggle
variées. IGNIS = **classification tabulaire, un seul template**, défaut-deny. C'est une
posture de sécurité assumée, mais un périmètre bien plus restreint.

---

## 4. Tableau de positionnement

| Dimension | Agents LLM (AIDE, AutoML-Agent, ML-Master, MLE-STAR, AutoMind, R&D-Agent, Data Interpreter) | **IGNIS** |
|-----------|:---:|:---:|
| Rôle du LLM | Décideur central (code libre) | **Borné, catalogué, validé** |
| Architecture | Arbre / multi-agent | **PEEM déterministe** |
| Coût | Élevé, reconnu comme problème | **Borné par conception** |
| Déterminisme / reproductibilité | Faible (prouvé) | **Fort** |
| Garde-fou avant action | Manque reconnu (VeriGuard émergent) | **Natif (Evaluator)** |
| Auditabilité / replay décision | Quasi absente | **Native (event-sourcing)** |
| Qualité modèle (benchmark public) | ✅ chiffrée (medals) | ❌ **non mesurée** |
| Périmètre | Full-pipeline, multimodal | Tabular, mono-template |

---

## 5. La « case blanche » d'IGNIS

Le croisement **« agent qui décide » × « déterministe + borné + auditable + garde-fou
natif »** est **vide côté produits** : tous les concurrents sont sur l'axe opposé
(LLM-first). La recherche la plus récente (VeriGuard, BudgetMLAgent) **valide ta
direction** mais reste au stade de papiers ou de correctifs partiels — pas d'agent complet
construit *déterministe-d'abord*. IGNIS occupe donc une niche réelle : **l'orchestrateur
de modèles gouverné, à coût borné et rejouable.**

---

## 6. Points faibles d'IGNIS — évaluation honnête

1. **Aucune validation publique** *(critique)* : contrairement à tous les concurrents,
   zéro score MLE-bench / Kaggle / AutoML Benchmark. C'est la faiblesse qui te rend
   incomparable.
2. **Plafond de qualité** : mono-template, sklearn, boosters mockés → tu ne peux pas
   prétendre rivaliser sur l'accuracy brute avec des agents qui explorent librement.
3. **Couche LLM peu profonde** : sélection sur catalogue de 7 items vs génération de code
   libre + recherche arborescente. Beaucoup moins flexible, moins créatif sur les cas non
   prévus.
4. **Périmètre étroit** : classification tabulaire seulement, là où les concurrents
   couvrent le full-pipeline multimodal.

---

## 7. Recommandations stratégiques

1. **Obtenir un chiffre public — priorité absolue.** Passer IGNIS sur l'**AutoML
   Benchmark d'OpenML** (voire un sous-ensemble MLE-bench tabulaire), même avec de vrais
   boosters. C'est ce qui referme la faiblesse n°1 et te rend comparable.
2. **Absorber plutôt qu'affronter.** Les moteurs concurrents deviennent tes composants :
   AutoGluon/FLAML comme *exécuteurs* (qualité), un agent code-gen borné (style AIDE) comme
   *fallback LLM* sous ton Evaluator (flexibilité), en gardant ton event-sourcing comme
   *control plane*.
3. **Capitaliser sur le narratif validé par la recherche** : déterminisme, coût borné,
   garde-fou natif, rejeu d'audit — ce sont les problèmes que l'état de l'art peine à
   résoudre. C'est ton positionnement défendable.

---

## 8. Sources

**Confirmées (vérification 3-0)**
- AutoML-Agent (ICML-25) — https://openreview.net/forum?id=p1UBWkOvZm
- AIDE (Weco) — https://github.com/WecoAI/aideml · https://arxiv.org/abs/2502.13138
- ML-Master — https://arxiv.org/pdf/2506.16499
- R&D-Agent (Microsoft) — https://arxiv.org/pdf/2505.14738

**Sourcées, non revérifiées (limite de session)**
- Data Interpreter (MetaGPT) — https://arxiv.org/abs/2402.18679
- AutoMind — https://arxiv.org/pdf/2506.10974
- MLE-STAR (Google) — https://arxiv.org/html/2506.15692v3
- MLE-bench (OpenAI) — https://arxiv.org/abs/2410.07095

**Preuves transverses (non-déterminisme / coût / garde-fous)**
- τ-bench (Sierra) — https://arxiv.org/pdf/2406.12045
- Non-déterminisme sous décodage glouton — https://arxiv.org/pdf/2408.04667
- BudgetMLAgent (coût borné) — https://arxiv.org/abs/2411.07464
- VeriGuard (garde-fous par vérification) — https://arxiv.org/html/2510.05156v1

---

*Note de fiabilité : les affirmations marquées « non revérifié » proviennent de sources
primaires citées mais n'ont pas passé le vote adversarial à 3 (interruption par limite de
session) — à reconfirmer avant usage en soutenance ou publication.*
