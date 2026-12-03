# S8 — Savoir de l'ingénieur et sources hybrides : le routage (TP5)

> Session 8 · Code : `src/S8_hybrid_router.py`. Il réutilise `S3_ingestion_kg.py` (graphe) et `S5_rag_chain.py` (notes) sans les modifier.

## 1. Deux sources, deux types de savoir

| Source | Type de question | Exemples AIAC |
|---|---|---|
| **Notes → VDB** | *comment, quand, combien, que faire* | « Comment emprunter un livre ? », « Que faire si je suis absent pour maladie ? » |
| **Graphe → KG** | *qui, où, lequel, lesquels, avant quoi* | « Qui coordonne Génie Électrique ? », « Quels modules faut-il avant Systèmes embarqués ? » |
| **Les deux** | question composée | « Qui préside le jury de délibération et où est son bureau ? » |

Le texte **explique** ; les tables et le graphe répondent à **qui, où, lequel**.
Les questions multi-sauts sont celles où le graphe bat le texte : aucun passage ne contient la réponse.

## 2. Le routeur

### Signaux extraits de la question

| Signal | Détection |
|---|---|
| `person` | un nom de personne présent dans le KG (nœuds `person`) |
| `module`, `filiere`, `service` | un nom présent dans le KG, après normalisation (accents, casse) |
| `topic` | un sujet du KG, directement ou via des alias (`bus` → `transport`, `prof` → `enseigne`, `PFE` → `stages`) |
| `intent` | mots interrogatifs : `qui`, `contacter`, `responsable` → contact · `où`, `bureau`, `bâtiment`, `étage` → lieu · `enseigne`, `prérequis`, `avant`, `coordonne`, `modules` → académique |

### Règles de décision

| Signaux | Route | Requête graphe |
|---|---|---|
| `person` + lieu | graphe | `office_of(person)` → bureau → bâtiment |
| `module` + `qui` / `enseigne` (+ lieu) | graphe | `teacher_of(module)` (+ `office_of`) |
| `module` + `prérequis` / `avant` | graphe | `prerequisites(module)` |
| `filiere` + `coordonne` / `modules` | graphe | `coordinator_of()`, `modules_of()` |
| `topic` + contact (+ lieu) | graphe | `contact_for(topic)` (+ `office_of`) |
| intent graphe **et** intent texte (« comment… et qui… ») | **les deux** | requête graphe + chaîne S5 |
| aucun signal graphe | notes | chaîne S5 |

**En cas de doute : les notes.** Elles ont un FLOOR ; le graphe n'en a pas.

### Repli (fallback)

`graphe sans résultat → notes → sous le FLOOR → abstention`.
Chaque chemin se termine par une **citation** ou une **abstention**.

## 3. Le LLM rédige aussi les réponses du graphe

Le graphe renvoie des **faits**, pas une réponse. Les faits sont transformés en lignes de source et passent
dans **le même prompt** que les chunks (S5) :

```
Sources :
[source: graph#1] Aérodynamique est enseigné par Mehdi Kettani, Professeur (Département Aéronautique). Bureau D-210 (bâtiment D, étage 2). E-mail : m.kettani@aiac.example.

Question : Qui enseigne Aérodynamique et où est son bureau ?
```

**Un seul format de citation pour le LLM.** Un premier essai donnait aux faits l'identifiant `[graph: modules.csv, contacts.csv]` :
qwen3:1.7b écrivait alors `[source: contacts.csv]` ou `[source: graph: filieres.csv]`, et le contrôle des citations rejetait des
réponses justes. Chaque fait reçoit donc un identifiant au même format que les chunks (`graph#1`). Après la génération,
`render_graph_citations()` le remplace par les fichiers réellement utilisés : l'utilisateur lit `[graph: modules.csv, contacts.csv, salles.csv]`.

**Le nom et le code du bureau en premier** dans le texte du fait : un petit modèle recopie mieux ce qui est en tête.

Pour une question composée (« les deux »), le prompt contient les faits du graphe **et** les chunks des notes ;
le LLM compose la réponse et cite les deux. FR-01 vaut aussi pour le graphe : la réponse dit **quels fichiers** ont été utilisés.

## 4. Un mauvais routage contourne le FLOOR

Le chemin graphe n'a pas de score de pertinence : une question mal routée vers le graphe produit **une
réponse, jamais une abstention**. Les erreurs de routage sont donc une nouvelle cause d'hallucination,
et le routeur a son propre gold set : `data/eval/routing.jsonl` (13 questions, route attendue + réponse attendue).

| Résultat | Valeur |
|---|---|
| Routes correctes | **13/13** (KPI-02 : ≥ 90 %) |
| Réponses correctes | **10/13** |

Les 3 réponses fausses sont **justes et citées, mais incomplètes** : le LLM omet le code du bureau (« bâtiment A, étage 2 » sans « A-201 »)
ou le nom de la personne (« le directeur des études » sans « Karim Tazi »). Aucune n'invente un fait.
Limites connues du routeur (exercices E1 et E2) : « Où se trouve la bibliothèque ? » part vers le graphe (bureau de la bibliothécaire),
et la composition « l'enseignant du prérequis » n'est pas gérée.

## 5. Pourquoi un routeur à règles, et pas un routeur LLM

| | Règles (retenu) | LLM routeur (`qwen3:1.7b` choisit l'outil) |
|---|---|---|
| Déterminisme | oui | non |
| Coût | nul | un appel LLM de plus par question |
| Testabilité | chaque règle explique sa décision (affichée en `--debug`) | boîte noire |
| Fiabilité avec un modèle de 1,7 B | — | faible sur le choix d'outil |
| Souplesse | faible : nouvelle formulation → nouvelle règle | élevée |

Le LLM reste celui qui **rédige** la réponse ; le routeur décide seulement **où chercher**.
Extension possible : comparer un routeur LLM sur `routing.jsonl` (précision, secondes par question).

## 6. Capturer le savoir tacite : la note RETEX

Le technicien Hamza Naciri sait quoi faire quand l'oscilloscope affiche « Self-test failed ».
Il l'écrit au format du corpus : `data/inbox/retex-oscilloscope.md` (avec `author` et `updated`).
C'est l'**externalisation** du modèle SECI (S1).

Ajouter du savoir est un **changement**, donc il a son test de régression :

```bash
python main.py --eval --save storage/base.json   # avant
python main.py --ingest                           # la porte (S9) accepte le RETEX
python main.py --eval --compare storage/base.json # après : 0 BROKEN attendu
```

## 7. Exercices du TP, sur notre corpus

- **E1** · Trouver deux formulations mal routées et corriger les règles, sans perdre de point sur `routing.jsonl`.
- **E2** · Composition : « Qui enseigne le prérequis de Gestion des connaissances ? » (deux sauts : REQUIRES puis TEACHES).
- **E3** · Ingérer le RETEX, relancer `--compare`, corriger ce qui casse **sans supprimer la note**.
