# S3 — Pipeline d'ingestion et ontologie du graphe (TP1)

> Session 3 · Code : `src/S3_ingestion_kg.py`. Lancé par `python main.py --ingest`.

## 1. Pourquoi un graphe ?

Question : « **Qui contacter pour une bourse, et dans quel bâtiment ?** »
Aucune note ne contient de nom de personne. La réponse est dans la **relation** entre trois tables :
`topics.csv` (bourses → Affaires estudiantines), `contacts.csv` (Hind Chraibi → Affaires estudiantines, bureau B-105)
et `salles.csv` (B-105 → bâtiment B). La recherche par similarité ne sait pas suivre ces liens ; le graphe, si.

À l'inverse, le graphe ne sait pas répondre à « Comment demander une bourse ? ». Il contient des
relations, pas des explications. **Graphe et vecteurs sont complémentaires** (routage en S8).

## 2. Le pipeline d'ingestion : cinq étapes

| Étape | Rôle | Ce qui casse sans elle (exemple AIAC) |
|---|---|---|
| `collect()` | lister les sources du périmètre (S2) | une source oubliée, ou un fichier hors périmètre ingéré |
| `extract()` | transformer chaque format en enregistrements simples (en-tête + corps, lignes CSV) | encodage, accents cassés |
| `normalize()` | clés canoniques : `strip()`, minuscules, **suppression des accents** | `Scolarite` ≠ `Scolarité`, `Paie ` ≠ `paie` : jointures qui échouent **en silence** |
| `enrich()` | ajouter ce qu'aucune source ne dit : sujet → service, note → âge, chunk → rôle | pas de propriétaire, pas de filtre, pas de fraîcheur |
| `load()` | écrire le KG (idempotent) et passer la main à l'index (S4) | doublons à chaque ré-exécution |

**Deux propriétés de production :**
- **Idempotence :** relancer `--ingest` deux fois donne le même graphe (`add_node` = « trouver ou créer », comme `MERGE` en Cypher).
- **Rapport qualité :** chaque exécution affiche le nombre d'éléments par étape, les lignes rejetées, les **doublons fusionnés** (`Amine Berrada ` apparaît deux fois) et les **orphelins** (une note dont le sujet n'a pas de service).

Sans la suppression des accents, `Bibliotheque` (contacts) et `Bibliothèque` (topics) deviennent deux services :
la bibliothécaire n'est plus rattachée au sujet `bibliotheque`, sans aucun message d'erreur.
Seul le rapport qualité le montre.

## 3. Questions de compétence → ontologie

On ne modélise **que** ce qu'une question exige.

| Question de compétence | Types de nœuds | Arêtes imposées |
|---|---|---|
| CQ1 Qui contacter pour *les bourses* ? | topic, service, person | topic –OWNED_BY→ service, person –MEMBER_OF→ service |
| CQ2 Où se trouve le bureau de *Karim Tazi* ? | person, room, building | person –OFFICE_IN→ room, room –LOCATED_IN→ building |
| CQ3 Quelle note explique *les examens* ? | note, topic | note –ABOUT→ topic |
| CQ4 Qui enseigne *Aérodynamique* ? | person, module | person –TEACHES→ module |
| CQ5 Quels modules faut-il avoir validés avant *Systèmes embarqués* ? | module | module –REQUIRES→ module |
| CQ6 Qui coordonne la filière *Génie Électrique* ? | person, filiere | person –COORDINATES→ filiere |
| CQ7 Quels modules compte la filière *Génie Informatique* ? | module, filiere | module –PART_OF→ filiere |
| CQ8 Quel département porte la filière *Génie Aéronautique* ? | filiere, service | filiere –HOSTED_BY→ service |
| CQ9 Quels modules enseigne *Leila Benjelloun* ? | rien de nouveau | CQ4 parcourue à l'envers |
| CQ10 Quels sujets couvre le service de *Youssef Alami* ? | rien de nouveau | CQ1 parcourue à l'envers |

### En code (`src/S3_ingestion_kg.py`)

```python
ONTOLOGY = {
    "ABOUT":       ("note",    "topic"),
    "OWNED_BY":    ("topic",   "service"),
    "MEMBER_OF":   ("person",  "service"),
    "OFFICE_IN":   ("person",  "room"),
    "LOCATED_IN":  ("room",    "building"),
    "TEACHES":     ("person",  "module"),
    "PART_OF":     ("module",  "filiere"),
    "REQUIRES":    ("module",  "module"),
    "COORDINATES": ("person",  "filiere"),
    "HOSTED_BY":   ("filiere", "service"),
}
```

`add_edge` vérifie chaque arête contre cette table : « une note OFFICE_IN une salle » échoue **au chargement**,
pas au moment de la question.

### Nœud ou propriété ?

- **Nœud** si une requête en part ou si plusieurs éléments le partagent : `room`, `building`, `service`.
- **Propriété** si elle ne fait que décrire : `email`, `fonction` (person), `etage` (room), `semestre` (module), `role` et `updated` (note).
- Un **service** et un **département** sont le même type `service` : `contacts.csv` les mélange dans la même colonne,
  et `filieres.csv` y fait référence.

## 4. Un exemple, sous forme de chemin

`bourses –OWNED_BY→ affaires estudiantines ←MEMBER_OF– Hind Chraibi –OFFICE_IN→ B-105 –LOCATED_IN→ B`

Pas de chemin → liste vide → **« je ne sais pas »**. Jamais une supposition.

## 5. Comptes de référence après un chargement propre

| | Nombre |
|---|---|
| Nœuds | **85** : 15 notes, 15 topics, 11 services (7 services + 4 départements), 13 personnes, 13 bureaux, 4 bâtiments, 4 filières, 10 modules |
| Arêtes | **105** : 15 ABOUT, 15 OWNED_BY, 13 MEMBER_OF, 13 OFFICE_IN, 13 LOCATED_IN, 10 TEACHES, 10 PART_OF, 8 REQUIRES, 4 COORDINATES, 4 HOSTED_BY |
| Orphelins | 0 |
| Doublons fusionnés | 1 (`Amine Berrada`) |

Après la purge FR-02 (`transport.md` date de 2025) : **84 nœuds, 104 arêtes**.
Après acceptation du RETEX de `data/inbox/` (S8) : une note et une arête ABOUT de plus.

## 6. Métadonnées capturées à l'ingestion, utilisées plus tard

| Métadonnée | Sert à | Session |
|---|---|---|
| `topic` | relier la note au service propriétaire (ABOUT) | S3, S8 |
| `role` | filtrer à l'index | S9 (FR-03) |
| `updated` | contrôle de fraîcheur et purge | S10 (FR-02) |
| id de note (`examens`) et de chunk (`examens#2`) | citation | S6 (FR-01) |
| `author` (inbox) | traçabilité du RETEX, porte d'ingestion | S8, S9 |

On ne peut pas filtrer, citer ou purger une information qui n'a pas été capturée à l'ingestion.

## 7. FR-02 : où vit la fraîcheur

- `enrich()` calcule l'âge de chaque note à partir de `updated` (référence : la date du jour).
- Une note de plus de **365 jours** est **exclue du chargement** : ni nœud dans le KG, ni chunk dans la VDB (S4).
- Le rapport qualité liste les notes purgées, pour que leur propriétaire les révise.

## 8. Choix technique : stockage du graphe

| Option | Pour | Contre | Choix |
|---|---|---|---|
| **networkx** (Python), sauvegardé en JSON | pur Python, lisible, suffisant pour ~100 nœuds | pas de langage de requête, tout en mémoire | **retenu** |
| Neo4j + Cypher | requêtes multi-sauts, contraintes | serveur hors Python, surdimensionné ici | à l'échelle |
| RDF + SPARQL | intégration entre organisations | coût de modélisation | non |

Le graphe est sauvegardé dans `storage/kg.json` par `--ingest` et relu à chaque question.
Les requêtes de parcours (`out()`, `into()`, puis les fonctions CQ1 à CQ10) sont écrites en Python.
