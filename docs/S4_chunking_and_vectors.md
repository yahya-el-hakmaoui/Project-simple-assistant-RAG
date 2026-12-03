# S4 — Chunking, embeddings et base vectorielle (TP2)

> Session 4 · Code : `src/S4_vector_index.py`. L'index est construit par `python main.py --ingest`.
> Règle de la séance : **chaque affirmation se termine par un chiffre mesuré sur le gold set.**

## 1. Ce qu'on rend cherchable

Le graphe ne sait rien dire de « Comment emprunter un livre ? » : la réponse est dans le **texte**
de `bibliotheque.md`. On découpe les notes en **chunks**, on transforme chaque chunk en vecteur
(embedding), puis on cherche les chunks les plus proches de la question.

`notes → chunks → vecteurs → index → recherche → Recall@k`

## 2. Deux familles de vecteurs

| | Creux (sparse) | Dense |
|---|---|---|
| Dans le projet | `tf_vector` de `utils.py` (comptage de mots), BM25 (S5) | `intfloat/multilingual-e5-small` (sentence-transformers) |
| Forces | codes exacts : `aiac@2026`, `D-210`, `2020`, `S5` | sens, paraphrases : « code internet » ≈ « mot de passe WiFi » |
| Faiblesses | synonymes, formes des mots (`absence` ≠ `absences`) | codes rares, nombres, négation |

Leurs forces sont complémentaires : S5 combine les deux (recherche hybride).

**Choix du modèle dense :** le corpus est **en français**, il faut donc un modèle multilingue.
`multilingual-e5-small` produit 384 dimensions, est léger (CPU) et figure en tête de MTEB pour sa taille.
Ce modèle attend les préfixes `query: ` (question) et `passage: ` (chunk) : sans eux il tourne quand même, mais avec de moins bons scores.
On normalise les vecteurs ; le cosinus devient alors un simple produit scalaire.

Changer de modèle = **ré-encoder tout le corpus**. Le nom du modèle est stocké avec chaque vecteur.

## 3. Stratégies de chunking comparées

| Stratégie | Description | Id de chunk |
|---|---|---|
| A · note entière | 1 chunk par note | `wifi` |
| B · phrases | 1 chunk par phrase | `wifi#0`, `wifi#1`… |
| C · fenêtre | phrases regroupées jusqu'à 40 mots, chevauchement de 8 mots, **préfixe de titre** (« WiFi › … ») | `wifi#0`, `wifi#1`… |

Chaque chunk garde sa note parente : la citation pointe vers la phrase, la purge supprime la note entière.

## 4. Mesure : le gold set et Recall@k

- **Recall@1** : le meilleur résultat vient-il de la bonne note ?
- **Recall@3** : la bonne note est-elle dans ce qu'on colle dans le prompt (k = 3) ?
- **Mots de contexte** : nombre moyen de mots dans le top 3, c'est-à-dire le coût du prompt en S5.

Calculé sur les questions **répondables** de `data/eval/gold.jsonl` (7) et de `gold_extended.jsonl` (20).
Avec 15 notes, le top 3 représente 20 % du corpus : Recall@3 dit peu de choses, Recall@1 compte davantage.

### Grille à remplir (sortie de `S4_vector_index.py` en mode `--debug`)

| Vecteurs × chunking | chunks | R@1 (gold) | R@3 (gold) | R@1 (étendu) | R@3 (étendu) | Mots de contexte |
|---|---|---|---|---|---|---|
| tf × A (note) | 14 | 0.86 | 1.00 | 0.80 | 0.85 | 172.8 |
| tf × B (phrases) | 61 | 1.00 | 1.00 | 0.80 | 0.85 | 41.9 |
| tf × C (fenêtre) | 31 | 1.00 | 1.00 | 0.85 | 0.85 | 96.1 |
| e5 × A (note) | 14 | 1.00 | 1.00 | 1.00 | 1.00 | 177.1 |
| e5 × B (phrases) | 61 | 0.86 | 1.00 | 0.90 | 1.00 | 44.9 |
| **e5 × C (fenêtre)** | 31 | **1.00** | **1.00** | **1.00** | **1.00** | 96.1 |

Mesuré le 2026-12-03 (`python -m src.S4_vector_index`), notes périmées exclues.

**Configuration retenue : e5 × C (fenêtre).** C'est la seule qui atteint 1.00 partout. Face à e5 × A (aussi 1.00),
elle envoie **45 % de mots en moins** au prompt (96 contre 177) et cite une portion de note, pas la note entière.
Le dense corrige ce que tf rate sur le gold étendu : les paraphrases (« code internet des invités », « l'argent des bourses »).
Les phrases seules (B) perdent leur sujet : e5 × B tombe à 0.86 en R@1.

Pour diagnostiquer un échec, on lit le chunk retrouvé **et** celui qui aurait dû l'être.

## 5. La base vectorielle

| Option | Pour | Contre | Choix |
|---|---|---|---|
| **ChromaDB** (persistant, Python) | pur Python, filtres de métadonnées, upsert et suppression par id, HNSW cosinus | moins performant à très grande échelle | **retenu** |
| FAISS | très rapide | pas de métadonnées ni de suppression simple | non |
| PostgreSQL + pgvector | SQL, jointures, transactions | serveur à installer | à l'échelle |

**Contenu de chaque enregistrement :** `id` (`examens#2`), `text`, `note`, `topic`, `role`, `updated`, `model`.

| Exigence | Comment Chroma la sert |
|---|---|
| Idempotence | `upsert` par id de chunk : ré-ingérer ne crée pas de doublon |
| FR-02 purge | `delete(where={"note": "transport"})` |
| FR-03 accès | **une collection par rôle** (`chunks_guest`, `chunks_student`, `chunks_staff`) : un chunk absent de l'index ne peut jamais être retrouvé (S9) |
| Changement de modèle | le champ `model` permet de détecter un index périmé |

Stockage : `storage/chroma/`, reconstruit par `--ingest`. Ce dossier n'est pas versionné.

**HNSW** est approximatif : il échange un peu de rappel contre de la vitesse. À 15 notes, c'est sans effet
mesurable, mais c'est le même mécanisme qu'à un million de chunks.

## 6. Pièges vérifiés

- La question doit être encodée avec **le même modèle** (et le préfixe `query: `) que les chunks : sinon les scores n'ont aucun sens, et aucune erreur n'apparaît.
- Le français compte plus de tokens par mot que l'anglais : surveiller la taille des chunks (e5-small tronque à 512 tokens).
- Filtrer **après** la recherche renvoie moins de k résultats, et fait fuiter du texte (S9).
