# Assistant AIAC — un RAG hybride (graphe + vecteurs) avec un LLM local

Un assistant de connaissances pour une école d'ingénieurs fictive, l'**AIAC**. Il répond aux questions
des étudiants, du personnel et des visiteurs à partir de **sources approuvées** :

- il **cite sa source** dans chaque réponse (`[source: examens#2]`, `[graph: contacts.csv]`) ;
- il dit **« je ne sais pas »** quand la réponse n'est pas dans les sources ;
- il **filtre selon le rôle** (`guest`, `student`, `staff`) dès l'index ;
- il combine une **base vectorielle** (le *comment* : les notes) et un **graphe de connaissances**
  (le *qui / où / lequel* : annuaire, bureaux, filières, modules, prérequis) ;
- la réponse est **rédigée par un LLM local**, `qwen3:1.7b` sur Ollama : aucune donnée ne quitte la machine.

Projet du module M152 *Information & Knowledge Management*. Il suit l'architecture de l'exemple du cours
(`simple-assistant`), avec **un module par session**.

```
données non structurées (notes)      données structurées (CSV)
               └───────────────┬───────────────┘
                          Ingestion (S3)  ◄── porte d'ingestion (S9)
               ┌───────────────┴───────────────┐
         VDB : Chroma (S4)               KG : networkx (S3)
               └───────────────┬───────────────┘
                     filtres RBAC / ABAC (S9)
                               │
              RAG + requêtes + routage (S5, S6, S8)
                               │
           Réponse rédigée par le LLM (qwen3:1.7b, Ollama)
```

---

## Prérequis

- **Python 3.12** (voir `.python-version`)
- **[Ollama](https://ollama.com)** installé et lancé, avec le modèle :

```bash
ollama pull qwen3:1.7b
ollama serve            # écoute sur http://localhost:11434 (souvent déjà lancé en service)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt     # ou : pip install -r requirements.txt
```

Au premier lancement, les modèles d'embedding et de reranking (Hugging Face) sont téléchargés une fois,
puis mis en cache.

## Utilisation

Tout passe par `main.py` :

```bash
# 1. Construire le graphe et l'index (à refaire seulement quand les données changent)
python main.py --ingest

# 2. Poser une question
python main.py --ask "Quel est le mot de passe WiFi des visiteurs ?"
python main.py --ask "Quelle note faut-il pour valider un module ?" --role student
python main.py --ask "Qui enseigne Aérodynamique et où est son bureau ?" --debug

# 2 bis. Plusieurs questions : les modèles ne sont chargés qu'une fois
python main.py --interactive --role staff     # commandes : :role student, :debug, :q

# 3. Mesurer
python main.py --eval                                   # gold set étendu, six métriques
python main.py --eval --save storage/base.json          # mémoriser une base
python main.py --eval --compare storage/base.json       # régression : FIXED / BROKEN
python main.py --capstone                               # scorecard du contrat FR/KPI
```

| Flag | Défaut | Rôle |
|---|---|---|
| `--ask "<question>"` | — | la question posée à l'assistant |
| `-i`, `--interactive` | désactivé | plusieurs questions d'affilée ; `:role`, `:debug`, `:q` |
| `--role {guest,student,staff}` | `guest` (`staff` pour `--eval`) | le rôle de l'utilisateur (RBAC, sans mot de passe : mini-projet) |
| `--ingest` | désactivé | relance l'ingestion (graphe + index), sinon on réutilise `storage/` |
| `--debug` | désactivé | affiche la sortie de **chaque étape** du pipeline, de la question à la réponse du LLM |
| `--eval` | désactivé | évalue l'assistant sur un gold set |
| `--gold <fichier>` | `data/eval/gold_extended.jsonl` | le gold set utilisé par `--eval` |
| `--save <fichier>` / `--compare <fichier>` | — | sauvegarde / comparaison pour le test de régression |
| `--capstone` | désactivé | vérifie chaque ligne du contrat et affiche le scorecard |
| `--today AAAA-MM-JJ` | date du jour | rejoue le contrôle de fraîcheur (FR-02) à une autre date |
| `--no-color` | désactivé | sortie sans couleurs |

Les flags peuvent se combiner : `python main.py --ingest --ask "…" --role staff --debug`.

### Temps de réponse

Au lancement, torch et les deux modèles (e5, cross-encoder) se chargent en **~20 s sur CPU**. Ensuite, une question
prend **3 à 8 s**, selon le nombre d'appels au LLM. Pour plusieurs questions, utilisez `--interactive` : le chargement n'a lieu qu'une fois.

### Couleurs

La sortie est colorée (codes ANSI) : réponse en vert, abstention en jaune, citations en cyan, une couleur par
session en `--debug`. Les couleurs sont désactivées automatiquement si la sortie est redirigée vers un fichier, ou avec
`--no-color` / la variable `NO_COLOR` ; `FORCE_COLOR=1` les force.

### Ce que montre `--debug`

Pour une question : le rôle et l'index utilisé → les signaux et la route choisie (notes, graphe ou les deux) →
la question réécrite → les classements dense et BM25 → la fusion RRF → les scores du reranker → la décision du FLOOR →
les faits du graphe → **le prompt exact envoyé au LLM** → la réponse brute → le contrôle des citations et de la fidélité → la réponse finale.

---

## Structure du projet

```
.
├── main.py                 point d'entrée CLI : lance tous les modules
├── requirements.txt
├── data/
│   ├── raw/                15 notes Markdown (en-tête topic / role / updated) → VDB
│   ├── structured/         topics, contacts, salles, filieres, modules (.csv) → KG
│   ├── inbox/              notes en attente : un RETEX et une note empoisonnée (S8, S9)
│   └── eval/               gold.jsonl, gold_extended.jsonl, routing.jsonl
├── docs/                   une fiche de conception par session (S1 à S10)
├── src/
│   ├── config.py           chemins, URL Ollama, modèle, FLOOR, rôles : réglages partagés
│   ├── utils.py            boîte à outils partagée : tokenisation FR, lecture des notes, cosinus
│   ├── llm_client.py       seul point de contact avec Ollama (local uniquement)
│   ├── S3_ingestion_kg.py  … S10_capstone.py   un module par session
└── storage/                généré par --ingest (graphe, index Chroma) ; non versionné
```

## Une session = une fiche + un module

| Session | Fiche | Module | Ce qu'il apporte |
|---|---|---|---|
| S1 | [S1_corpus_and_knowledge.md](docs/S1_corpus_and_knowledge.md) | — | savoir explicite / tacite, SECI, le problème |
| S2 · TD1 | [S2_knowledge_map_and_spec.md](docs/S2_knowledge_map_and_spec.md) | — | carte des savoirs critiques, **contrat FR / KPI** |
| S3 · TP1 | [S3_ontology.md](docs/S3_ontology.md) | `S3_ingestion_kg.py` | ingestion en 5 étapes, ontologie, graphe de connaissances |
| S4 · TP2 | [S4_chunking_and_vectors.md](docs/S4_chunking_and_vectors.md) | `S4_vector_index.py` | chunking, embeddings, base vectorielle, Recall@k |
| S5 · TP3 | [S5_rag_chain.md](docs/S5_rag_chain.md) | `S5_rag_chain.py` | recherche hybride, RRF, rerank, prompt ancré, appel au LLM |
| S6 · TP3 | [S6_traceability.md](docs/S6_traceability.md) | `S6_traceability.py` | citations, fidélité, FLOOR, réécriture |
| S7 · TP4 | [S7_evaluation.md](docs/S7_evaluation.md) | `S7_evaluation.py` | gold set, six métriques, causes d'échec, régression |
| S8 · TP5 | [S8_hybrid_routing.md](docs/S8_hybrid_routing.md) | `S8_hybrid_router.py` | routage notes / graphe, composition, repli, RETEX |
| S9 · TP6 | [S9_access_security.md](docs/S9_access_security.md) | `S9_access_control.py` | RBAC / ABAC à l'index, porte d'ingestion, souveraineté |
| S10 | [S10_capstone_defense.md](docs/S10_capstone_defense.md) | `S10_capstone.py` | scorecard du contrat, soutenance |

Chaque module importe les précédents **sans les modifier** : l'architecture suit le cours.

## Les données

| Dossier | Contenu |
|---|---|
| `data/raw/` | 15 notes : 8 publiques (`all`), 5 étudiants (`student`), 2 personnel (`staff`). `transport.md` est volontairement périmée (2025). |
| `data/structured/` | 5 CSV volontairement « sales » (espaces, casse, accents manquants, un doublon) pour exercer `normalize()` |
| `data/inbox/` | `retex-oscilloscope.md` (à accepter) et `annonce-wifi.md` (injection de prompt, à mettre en quarantaine) |
| `data/eval/` | `gold.jsonl` (8 questions), `gold_extended.jsonl` (27 : 20 à répondre, 7 à refuser), `routing.jsonl` (13) |

> Tout le contenu est **fictif** : noms, règlements, chiffres. Les e-mails utilisent le domaine réservé `aiac.example`.

## Le contrat

| Ligne | Le système doit… |
|---|---|
| FR-01 | répondre à partir des sources approuvées et citer la source dans chaque réponse |
| FR-02 | purger les notes non révisées depuis plus de 365 jours |
| FR-03 | filtrer les notes restreintes à l'index, sur tous les chemins |
| FR-04 | s'abstenir quand la réponse n'est pas dans les sources |
| FR-05 | répondre aux questions *qui / où / lequel* à partir du graphe, en citant les fichiers |
| FR-06 | mettre en quarantaine les notes entrantes qui donnent des ordres ou demandent des identifiants |
| FR-07 | ne rien envoyer hors de la machine |
| KPI-01 | ≥ 90 % de réponses correctes et citées, 100 % d'abstentions correctes (gold étendu) |
| KPI-02 | ≥ 90 % de routes correctes (`routing.jsonl`) |
| KPI-03 | 0 fuite, pour chaque rôle |

Le détail et les preuves sont dans [S2](docs/S2_knowledge_map_and_spec.md) et [S10](docs/S10_capstone_defense.md).

## Résultats

Mesurés le 2026-12-03 avec `qwen3:1.7b`, sur un CPU (le modèle n'est qu'à 4 % sur le GPU, faute de VRAM). Détails dans `docs/`.

| Mesure | Résultat |
|---|---|
| Ingestion | 85 nœuds, 105 arêtes ; 1 note purgée (`transport`) ; 1 note en quarantaine (`annonce-wifi`) ; RETEX accepté |
| Recherche (e5 × fenêtre) | Recall@1 = 1.00 sur les deux gold sets |
| Gold étendu, rôle staff | réponses 17/20 (85 %, IC 64-95 %) ; abstentions 7/7 ; 0 fuite |
| Routage | 13/13 routes ; 10/13 réponses complètes |
| Scorecard (`python -m src.S10_capstone`) | **8/10 lignes MET** (FR-05 et KPI-01 NOT MET, causes dans `docs/S10`) |
| Tests | `pytest` : 68 tests, dont 6 avec le LLM |

## Tests

```bash
pytest                  # tous les tests ; ceux marqués llm sont sautés si Ollama ne répond pas
pytest -m "not llm"     # sans le LLM
```

Chaque module se lance aussi seul, comme les labs du cours : `python -m src.S3_ingestion_kg`, `python -m src.S4_vector_index`, …

## Choix techniques

| Composant | Choix | Pourquoi |
|---|---|---|
| LLM | `qwen3:1.7b` via Ollama, `temperature 0`, `think: false` | imposé ; local ; reproductible |
| Graphe | networkx, sauvegardé en JSON | pur Python, suffisant pour ~100 nœuds |
| Base vectorielle | ChromaDB persistant, une collection par rôle | filtres de métadonnées, upsert / suppression par id |
| Embeddings | `intfloat/multilingual-e5-small` | corpus en français, léger sur CPU |
| Recherche lexicale | BM25 (`rank_bm25`), analyseur français | codes exacts : `aiac@2026`, `D-210` |
| Reranker | cross-encoder multilingue | lit la question et le chunk ensemble |
| Routeur | règles | déterministe, testable ; un LLM de 1,7 B choisit mal l'outil |

Chaque choix est justifié, avec son alternative, dans la fiche de la session correspondante.

## Limites

- `qwen3:1.7b` suit parfois mal les consignes : les citations et l'abstention sont donc **contrôlées par le code**.
- Le rôle n'est pas authentifié (`--role staff` suffit) : en production, il viendrait de l'annuaire.
- La porte d'ingestion repose sur des règles : c'est le gold set qui détecte ce qui passe au travers.
- Le gold set est petit : les résultats sont donnés avec un intervalle de confiance.
