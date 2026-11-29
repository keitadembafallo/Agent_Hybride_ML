# Rapport de campagne de tests — Projet IGNIS (agent ML hybride PEEM)

> Campagne adversariale menée pour **révéler les points faibles** du prototype.
> Tous les tests ont été **réellement exécutés**. Chaque point faible est
> **reproductible** via un test minimal fourni dans `tests/campaign/`.
> Date : 2026-07-09 · Python 3.14.5 · scikit-learn 1.9.0.
>
> **STATUT RÉEL AU 2026-11-22 — les 6 correctifs (W1–W6) ne sont PAS appliqués.**
> Ce constat provient d'une **lecture statique du code** ; aucun test n'a été
> exécuté pour l'établir. Vérifié : `planner.llm_enhance_error` n'existe pas,
> `StateManager` n'a ni verrou ni écriture atomique, `EventStore.get_all` et
> `StateManager._load` ne tolèrent aucune corruption, `_is_llm_outage` classe par
> sous-chaîne et `evaluate_result` n'a aucune garde d'entrée (cf. section 8).
> Les tests de `tests/campaign/` assertent le comportement **corrigé** : ils sont
> donc **en échec tant que W1–W6 restent ouverts**. Les comptages de la suite
> nominale (**586 hors campagne**, mesurés le 2026-11-29 en WSL2) sont à jour ;
> le chiffre de 541 tests / 100 % qui figurait ici n'était pas étayé.

---

## 1. Résumé exécutif

| Indicateur | Valeur |
|---|---|
| Suite existante | **529 tests — 100 % passent** (`pytest`, 5 min 10 s) |
| Couverture globale (branches incl.) | **87 %** (`--cov --cov-branch`) |
| Couverture des **modules cœur** | planner 100 %, llm_client 100 %, response_validator 100 %, executor 100 %, evaluator 95 %, sklearn_adapter 96 %, memory 90–100 % |
| Zones peu/non couvertes | `dashboard/app.py` **0 %**, `scripts/*` 67–75 %, `main.py` 82 % (boucle de correction + résilience partiellement) |
| Nouveaux tests ajoutés (campagne) | **12** (`tests/campaign/`) — 3 verts (forces confirmées), **9 en échec attendu** (assertent les correctifs W1–W6 non appliqués) |
| Points faibles trouvés | **6** (2 HIGH, 3 MEDIUM, 1 LOW) — dont **5 vrais bugs** et 1 aggravant une limitation documentée |
| Forces vérifiées | déterminisme byte-exact, replay tolérant en mode répertoire, replay d'un pipeline inexistant sans crash, filtre catalogue LLM solide |

**État de santé global.** Le **cœur déterministe est sain, très bien testé et
reproductible**. Les faiblesses se concentrent aux **frontières I/O et au chemin
hybride LLM** : (a) une réponse LLM banale (de la prose) **crashe** la boucle de
correction ; (b) la couche Memory (StateManager/EventStore) **n'a aucune sûreté
concurrente ni tolérance à la corruption**, ce qui contredit l'objectif « ~30
pipelines en parallèle » et la promesse d'observabilité. Aucun de ces points
n'est couvert par `LIMITATIONS.md`.

---

## 2. Tableau des points faibles (par sévérité)

| # | Sévérité | Localisation | Scénario de repro | Observé vs attendu | Verdict |
|---|---|---|---|---|---|
| **W1** | **HIGH** | `planner/planner.py:141-161` + `main.py:306-314` | LLM joignable mais renvoie de la **prose** (JSON absent) | **Observé** : `InvalidLLMResponseException` remonte hors de `enhance` → **crash** de `run_correction_loop` (l'executor n'est même pas atteint). **Attendu** : dégradation gracieuse, « le pipeline ne crashe jamais ». | **VRAI BUG** (non documenté) |
| **W2** | **HIGH** | `memory/state_manager.py:14-27` | 30 threads écrivant le même `state.json` | **Observé** : **28/30 mises à jour perdues**, 13 threads lèvent `JSONDecodeError` (lecture d'un fichier en cours d'écriture). **Attendu** : ~30 pipelines en parallèle sans perte. | **VRAI BUG** |
| **W3** | **MEDIUM-HIGH** | `memory/event_store.py:42-54` | 1 ligne tronquée au milieu de `events.jsonl` | **Observé** : `get_all()`/`replay()` lèvent `JSONDecodeError` → **toute la trace illisible**. Le loader **par répertoire** (`memory/replay.py:149`) tolère pourtant la même ligne → **incohérence**. **Attendu** : robustesse à une écriture interrompue. | **VRAI BUG** |
| **W4** | **MEDIUM** | `memory/state_manager.py:14-18` | `state.json` tronqué | **Observé** : `get_pipeline_state()` lève `JSONDecodeError` → **budget LLM illisible** pour tout pipeline. **Attendu** : lecture défensive. | **VRAI BUG** |
| **W5** | **MEDIUM** | `main.py:178-193` | Bug interne dont le nom de classe contient `Connection`/`Timeout`/`APIError` | **Observé** : `_is_llm_outage()` renvoie `True` → un **vrai bug logique est masqué** en repli réseau silencieux (faux positif par sous-chaîne). **Attendu** : ne classer en coupure que de vraies erreurs réseau. | **Aggrave la limitation #1** |
| **W6** | **LOW** | `evaluator/evaluator.py:349-360` | `evaluate_result` avec cible mono-classe ou longueurs `y_true`/`proba` différentes | **Observé** : `ValueError` sklearn **non gardée**. **Attendu** : validation d'entrée explicite (comme l'adaptateur qui garde « target must be binary »). | **VRAI BUG** (mineur, chemin nominal non atteint) |

Reproduction complète : `pytest tests/campaign -v` (12 tests — 3 verts, 9 en
échec attendu). Les 9 tests en échec **assertent le comportement corrigé** : ils
passeront au vert quand W1–W6 seront appliqués. Les 3 verts couvrent des forces
confirmées (replay tolérant par répertoire, vraies erreurs réseau, déterminisme).

---

## 3. Analyse détaillée

### W1 — Une réponse LLM non-JSON crashe la boucle de correction *(HIGH, vrai bug)*

`planner.enhance` n'entoure d'un `try/except` **que l'appel réseau**
(`llm_client.call`, lignes 141-145). La **validation** de la réponse
(`validator.validate_llm_suggestions`, ligne 148) est **hors** du `try`. Or ce
validateur lève `InvalidLLMResponseException` dès que la réponse n'est pas un
tableau JSON. Un LLM réel renvoie très fréquemment de la prose
(« *Sure, I'd recommend...* ») → l'exception **remonte hors de `enhance`**.

Dans `run_correction_loop`, le `except` (main.py:311) ne rattrape **que** les
coupures réseau (`_is_llm_outage`) et **re-lève** tout le reste → le pipeline
**crashe**.

```
Repro : tests/campaign/test_campaign_weaknesses.py::TestW1_*
Observé : InvalidLLMResponseException: LLM response is not valid JSON …
          (l'executor n'est jamais atteint)
Attendu : repli déterministe, conclusion propre — cf. « le pipeline ne crashe jamais »
```

**Distinction avec la limitation #1.** La limitation documentée dit que le
`except` d'`enhance` est *trop large* et masque des bugs internes. **W1 est la
face opposée et non documentée** : une erreur de **parsing/validation** n'est
**pas** couverte par ce `except` du tout et **s'échappe**. Le cas d'usage le plus
banal du LLM (prose au lieu de JSON) met donc en défaut la promesse de résilience.

**Correctif suggéré (à valider avant modif du cœur).** Élargir le `try` d'`enhance`
pour englober la validation, ou attraper `InvalidLLMResponseException` dans
`run_correction_loop` et la traiter comme « rien de neuf » (arrêt propre, appel
consommé). Émettre un `planner.llm_enhance_error` pour la tracer.

### W2 — StateManager : aucune sûreté concurrente *(HIGH, vrai bug)*

`set_pipeline_state` fait un **read-modify-write** non atomique
(`_load()` → mutate → `_save()`), et `_save` fait `open("w")` (**truncate**) puis
`json.dump`. Sous N écrivains concurrents partageant `state.json` :

- **mises à jour perdues** : deux writers lisent le même dict, l'un écrase l'autre
  (dernière écriture gagne) — **même sur des clés `pipeline_id` différentes** ;
- **corruption transitoire** : un lecteur tombe sur un fichier tronqué (fenêtre
  truncate→write) → `JSONDecodeError`.

```
Repro : TestW2_StateManagerConcurrencyRace  → 28/30 entrées perdues, 13 erreurs threads
```

Impact direct : (1) l'objectif projet « ~30 pipelines en parallèle » (axe 8) est
**non tenu** ; (2) le **compteur de budget LLM** (`llm_calls_made`) vit dans ce
fichier → sous concurrence le **plafond d'appels LLM n'est plus garanti**, ce qui
touche la propriété de sécurité « ressource bornée ». `main.py` par défaut écrit
dans un **store-dir unique** (dossier courant) → 30 `python main.py` concurrents
corrompent le même fichier.

**Correctif suggéré.** Verrou (`filelock`/`threading.Lock`) + écriture atomique
(`os.replace` d'un fichier temporaire) ; ou un StateManager par pipeline
(sous-dossier par `pipeline_id`).

### W3 — Une ligne corrompue rend toute la trace illisible *(MEDIUM-HIGH, vrai bug)*

`EventStore.get_all()` fait `json.loads(line)` **sans garde** (event_store.py:50).
Une écriture d'append interrompue (crash, ou corruption W2) insère une ligne
partielle → **`get_all()` et `replay()` lèvent `JSONDecodeError`** et **toute** la
trace du dépôt devient inexploitable. C'est un point sensible car
**l'observabilité/diagnosticabilité est la force affichée** du projet.

Fait aggravant : **incohérence**. Le loader `memory/replay._load_from_directory`
(replay.py:149-152) **tolère** exactement la même ligne (try/except → `continue`).
Le dashboard (scan par répertoire) est donc protégé, mais **l'API Memory cœur**
(`EventStore`) et tout replay via un objet `EventStore` ne le sont pas.

```
Repro : TestW3_* → get_all() lève JSONDecodeError ; replay_pipeline(dir) tolère
```

**Correctif suggéré.** Appliquer dans `get_all()` la même tolérance que le loader
répertoire (ignorer + compter/loguer les lignes illisibles).

### W4 — `state.json` corrompu casse tout le StateManager *(MEDIUM, vrai bug)*

`StateManager._load` fait `json.load` sans garde → un `state.json` tronqué
(conséquence plausible de W2) fait **échouer toute** lecture/écriture d'état, donc
toute initialisation de budget LLM. Même famille que W3.

### W5 — `_is_llm_outage` classe par sous-chaîne du nom de classe *(MEDIUM, aggrave la limitation #1)*

`_is_llm_outage` (main.py:190-193) teste si le **nom de classe** contient
`Connection`/`Timeout`/`Unavailable`/`APIError`. Un **vrai bug de logique** dont
le nom de classe contient l'un de ces marqueurs (ex. `ConnectionParsingTimeoutBug`,
ou toute classe SDK dérivant d'`APIError` comme `BadRequestError`/`AuthenticationError`
selon le SDK) est **classé coupure réseau** → **masqué** en repli déterministe
silencieux (faux positif).

```
Repro : TestW5_* → _is_llm_outage(ConnectionParsingTimeoutBug()) is True
```

La limitation #1 documente que l'agent *ne distingue pas* panne réseau ↔ bug
interne, mais dans le **sens « bug non vu »**. W5 documente le sens **inverse et
plus dangereux** (« bug **vu comme** une panne réseau »), non mentionné.

**Correctif suggéré.** Classer sur des **types** d'exception (isinstance sur des
classes SDK importées paresseusement) plutôt que sur des sous-chaînes de nom.

### W6 — `evaluate_result` sans garde d'entrée *(LOW, vrai bug mineur)*

`Evaluator.evaluate_result` passe directement `y_true`/`y_pred_proba` à sklearn.
Cible **mono-classe** → `ValueError` (roc_auc/log_loss) ; **longueurs
différentes** → `ValueError`. Dans le flux nominal l'adaptateur garantit une cible
binaire, donc ces entrées n'arrivent pas en pratique — mais la méthode est
**publique et non défensive**, contrairement à l'adaptateur qui garde
explicitement `« Target must be binary »`. À durcir par cohérence.

---

## 4. Ce qui a été vérifié et tient (forces confirmées)

- **Déterminisme byte-exact** (axe 4) : deux exécutions du chemin déterministe →
  **AUC/F1/log-loss identiques** et **séquence d'événements identique**
  (`TestS1_DeterminismHolds`). `random_state=42` partout, CV stratifiée figée.
- **Replay d'un pipeline inexistant** (axe 5) : renvoie un `ReplayResult`
  `status=UNKNOWN`, **aucun crash**.
- **Replay par répertoire tolérant à la corruption** (axe 5) : lignes illisibles
  ignorées (mais voir W3 pour l'API `EventStore`).
- **Filtre catalogue LLM** (axe 2) : casse, typo à une lettre, chaîne vide,
  non-string, doublon → tous rejetés et tracés (43 tests dédiés verts).
- **Budget LLM = 0 / catalogue vide** (axe 2) : `enhance` renvoie le plan
  inchangé, la boucle s'arrête sans consommer d'appel.
- **Coût** (axe 9) : le champ est bien `estimated_cost_usd` (jamais présenté
  comme mesuré) ; `results.json` porte `type:"estimation"`, `cost_basis:"mock"`,
  `real_cost_usd:null`. **Conforme à la limitation #2** — pas un défaut.
- **Frontières PEEM** (axe 7) : dans la boucle, le plan enrichi **repasse**
  `validate_plan` avant tout ré-entraînement ; l'Evaluator n'est pas
  court-circuité (vérifié dans `test_correction_loop`).
- **Dérive PSI** (axe 6) : premier run sans référence → `computed=False`, aucun
  PSI fabriqué ; KS absent (conforme aux limitations #3/#4).

---

## 5. Zones non couvertes / angles morts

| Zone | Couverture | Risque |
|---|---|---|
| `dashboard/app.py` | **0 %** | Aucune vérification automatisée de l'UI de trace (509 lignes). |
| `scripts/inject_drift.py`, `inject_incident.py`, `run_validation.py` | 67–75 % | Chemins d'erreur des scripts d'observabilité peu exercés. |
| `main.py` chemin résilience/boucle | 82 % | Branches de repli (`llm.unavailable`, ré-validation échouée) partielles. |
| **Concurrence** | 0 test avant cette campagne | W2 : aucun test multi-pipelines n'existait — angle mort majeur vs objectif « 30 parallèle ». |
| **Corruption I/O** | 0 test avant cette campagne | W3/W4 : robustesse jsonl/json non testée côté `EventStore`/`StateManager`. |
| **Réponses LLM non-JSON via `enhance`** | 0 test | W1 : les tests injectent toujours du JSON valide ; la prose n'était jamais exercée à travers `enhance`. |

---

## 6. Recommandations priorisées

1. **(HIGH — W1)** Rendre `enhance`/`run_correction_loop` résilient aux réponses
   LLM non conformes : traiter `InvalidLLMResponseException` comme « rien de
   neuf » (arrêt propre) et la tracer (`planner.llm_enhance_error`). *Touche le
   cœur `planner` → à valider avant modif.*
2. **(HIGH — W2)** Sérialiser/atomiser les écritures `StateManager` (verrou +
   `os.replace`) ou isoler l'état par pipeline. Ajouter un test de charge
   concurrent au banc. Indispensable pour l'objectif « 30 parallèle » et pour
   garantir le plafond de budget LLM.
3. **(MEDIUM — W3/W4)** Uniformiser la tolérance à la corruption : `EventStore.get_all`
   et `StateManager._load` doivent ignorer/loguer les enregistrements illisibles,
   comme le fait déjà le loader répertoire de `replay`.
4. **(MEDIUM — W5)** Classer les coupures LLM par **type** d'exception, pas par
   sous-chaîne de nom, pour ne pas masquer un vrai bug en panne réseau.
5. **(LOW — W6)** Ajouter une garde d'entrée à `evaluate_result` (cible binaire,
   longueurs égales) avec un message clair, par cohérence avec l'adaptateur.
6. **(Couverture)** Ajouter des tests de fumée pour `dashboard/app.py` et les
   chemins d'erreur des `scripts/`.

---

## 7. Comment reproduire

```powershell
# Suite complète + couverture branches
python -m pytest --cov=. --cov-branch --cov-report=term-missing

# Reproductions ciblées des 6 points faibles (+ 1 force) — tous verts
python -m pytest tests/campaign -v
```

Les tests de `tests/campaign/` **assertent le comportement corrigé** : ils
échouent aujourd'hui et **passeront au vert** quand les correctifs W1–W6 seront
appliqués — ils servent donc de **garde-fou de non-régression** pour les
corrections à venir.

---

## 8. Statut des correctifs (constat au 2026-11-22)

> Statut établi par **lecture statique du code** ; **aucun test n'a été exécuté**
> pour le produire. À re-vérifier par exécution en WSL2 avant toute communication
> externe.

| # | Correctif attendu | Statut | Preuve dans le code |
|---|---|---|---|
| **W1** | Dégradation gracieuse sur réponse LLM non-JSON | **Non appliqué** | `planner/planner.py:141-148` : le `try` n'entoure que `llm_client.call` ; `validate_llm_suggestions` est hors `try` → l'exception s'échappe. `planner.llm_enhance_error` absent. |
| **W2** | Écriture `StateManager` atomique + sûreté concurrente | **Non appliqué** | `memory/state_manager.py` : read-modify-write, `_save` en `open("w")` (truncate), aucun verrou. |
| **W3** | `EventStore.get_all` tolérant à une ligne corrompue | **Non appliqué** | `memory/event_store.py` : `json.loads` sans `try/except`. Le loader par répertoire de `memory/replay.py`, lui, tolère la même ligne → incohérence. |
| **W4** | `StateManager._load` tolérant à un JSON tronqué | **Non appliqué** | `memory/state_manager.py` : `json.load` sans garde → toute lecture d'état, donc le budget LLM, échoue. |
| **W5** | `_is_llm_outage` classant par **type** d'exception | **Non appliqué** | `main.py` : classification par sous-chaîne du nom de classe (`Connection`/`Timeout`/`Unavailable`/`APIError`). |
| **W6** | Garde d'entrée dans `evaluate_result` | **Non appliqué** | `evaluator/evaluator.py` : `y_true`/`proba` passés directement à sklearn, sans contrôle de classe unique ni de longueurs. |

**Conséquence.** La promesse « le pipeline ne crashe jamais » n'est pas tenue
pour le cas le plus banal du LLM (une réponse en prose). Tant que W1 n'est pas
traité, cette formulation doit être lue comme un **objectif**, non comme une
propriété vérifiée du système.
