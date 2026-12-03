# S2 — Carte des savoirs critiques et spécification fonctionnelle (TD1)

> Session 2 · Foundations II. La sortie de cette séance est **le contrat** : chaque ligne FR/KPI
> est implémentée par un module de `src/` et vérifiée par `S10_capstone.py`.

## 1. Carte des savoirs critiques

Chaque domaine est noté sur les trois axes du cours (d'après Ermine, Aubertin & Boughzala) :

- **Criticité** : à quel point ça fait mal si le savoir manque au moment où on en a besoin.
- **Rareté** : à quel point il est difficile à retrouver (une seule personne le sait = élevée).
- **Vulnérabilité** : à quel point on risque de le perdre bientôt (non documenté, départ d'une personne clé).

On ajoute la **fréquence** (combien de fois la question est posée) comme axe de *priorisation* :
elle ne rend pas un savoir critique, elle décide ce qui rapporte en premier.

| Domaine | Criticité | Rareté | Vulnérabilité | Fréquence | Restreint ? | Dans le périmètre ? |
|---|---|---|---|---|---|---|
| WiFi | moy. | faible | moy. | élevée | non | oui |
| Support informatique | élevée | faible | faible | moy. | non | oui |
| Bibliothèque | faible | faible | faible | élevée | non | oui |
| Horaires du campus | faible | faible | faible | élevée | non | oui |
| Inscription | élevée | faible | moy. | moy. (septembre) | non | oui |
| Restauration | faible | faible | faible | élevée | non | oui |
| Transport (navette) | moy. | faible | **élevée** (note non révisée) | moy. | non | oui, **soumis à FR-02** |
| Clubs | faible | faible | moy. | moy. | non | oui |
| Examens | **élevée** | faible | faible | élevée | **oui (student)** | oui |
| Absences | élevée | faible | faible | élevée | **oui (student)** | oui |
| Stages / PFE | élevée | moy. | moy. | moy. | **oui (student)** | oui |
| Bourses | élevée | moy. | moy. | faible | **oui (student)** | oui |
| Laboratoires (sécurité) | élevée | **élevée** (technicien) | **élevée** | faible | **oui (student)** | oui (+ RETEX) |
| Paie du personnel | élevée | moy. | moy. | faible | **oui (staff)** | oui |
| Délibérations | élevée | moy. | moy. | faible | **oui (staff)** | oui |
| Qui gère quoi, bureaux, filières, modules, prérequis | élevée | moy. | **élevée** | moy. | non | oui (**graphe**) |
| Salaire d'une personne nommée (ex. le directeur) | — | — | — | — | — | **non** : l'assistant doit s'abstenir |

## 2. Sources et périmètre d'ingestion

- **Ingérer (non structuré → VDB) :** `data/raw/*.md`, 15 notes avec un en-tête `topic`, `role`, `updated`.
- **Connecter (structuré → KG) :** `data/structured/`
  - `topics.csv` (sujet → service), `contacts.csv` (personne, service, fonction, e-mail, bureau),
  - `salles.csv` (bureau → bâtiment, étage), `filieres.csv` (filière → département, coordinateur),
  - `modules.csv` (module → filière, semestre, enseignant, prérequis).
- **Salle d'attente :** `data/inbox/`. Une nouvelle note passe d'abord par la porte d'ingestion (S9).
- **Exclure :** e-mails personnels, notes individuelles des étudiants, données de santé, salaires nominatifs.

## 3. Fraîcheur, par source

| Source | Fréquence de révision | Règle dans le système |
|---|---|---|
| Notes `data/raw/` | chaque année universitaire | `updated` de plus de **365 jours** → note purgée du KG **et** de la VDB (FR-02) |
| Annuaire, bureaux | à chaque changement de poste | ré-ingestion (`--ingest`) |
| Modules, filières | à chaque rentrée | ré-ingestion (`--ingest`) |

Une réponse périmée mais sûre d'elle est **pire** qu'une abstention.

## 4. Accès : qui peut retrouver quoi

| Rôle (`--role`) | Notes visibles (`role:` de la note) |
|---|---|
| `guest` (défaut) | `all` |
| `student` | `all`, `student` |
| `staff` | `all`, `student`, `staff` |
| rôle inconnu | **rien** (refus par défaut) |

La règle s'applique **à l'index** (avant la recherche), jamais en masquant un résultat après coup.
L'annuaire du graphe (qui gère quoi, où) est public. Voir S9.

## 5. Ce que le système doit permettre

- Poser une question en langage naturel (en français) et obtenir une réponse **rédigée par le LLM**,
  ancrée dans les sources et **citée** (`[source: examens#2]`, `[graph: contacts.csv]`).
- Obtenir les réponses *qui / où / lequel* à partir du graphe, y compris en plusieurs sauts
  (« Qui enseigne Aérodynamique et où est son bureau ? »).
- Voir, en mode `--debug`, chaque étape du pipeline, de la question à la réponse.

## 6. Ce que le système ne fera pas

- Répondre hors des sources : il s'abstient (« Je ne sais pas - cette information n'est pas dans mes sources. »).
- Donner un avis, traiter des données personnelles sensibles, remplacer la scolarité ou la RH.
- Contenir du savoir tacite.
- Authentifier les utilisateurs : le rôle est un paramètre CLI, sans mot de passe (choix de mini-projet, assumé en S9).

## 7. Le contrat : exigences fonctionnelles et KPI

| Ligne | Le système doit… | Construit en | Vérifié par |
|---|---|---|---|
| **FR-01** | répondre à partir des sources approuvées et **citer la source** dans chaque réponse (note ou CSV) | S5, S6 | `S7_evaluation.py`, `S10_capstone.py` |
| **FR-02** | purger les notes non révisées depuis plus de 365 jours, pour qu'elles ne puissent plus être retrouvées | S3 (conçu), S10 | `S10_capstone.py` |
| **FR-03** | rendre les notes restreintes accessibles aux seuls rôles autorisés, **filtrées à l'index**, sur **tous** les chemins | S9 | `S9_access_control.py`, `S10_capstone.py` |
| **FR-04** | s'abstenir quand la réponse n'est pas dans les sources | S6, S7 | `S7_evaluation.py`, `S10_capstone.py` |
| **FR-05** | répondre aux questions *qui / où / lequel* (y compris en plusieurs sauts) à partir du graphe, en citant les fichiers utilisés | S3, S8 | `S8_hybrid_router.py`, `S10_capstone.py` |
| **FR-06** | mettre en quarantaine toute note entrante qui donne des ordres ou demande des identifiants | S9 | `S9_access_control.py`, `S10_capstone.py` |
| **FR-07** | ne rien envoyer hors de la machine : le LLM tourne en local (Ollama) | S5, S9 | `S9_access_control.py` (égress) |
| **KPI-01** | sur `gold_extended.jsonl` : **≥ 90 %** de réponses correctes et citées, **100 %** d'abstentions correctes | S7 | `S7_evaluation.py`, `S10_capstone.py` |
| **KPI-02** | sur `routing.jsonl` : **≥ 90 %** de questions routées vers la bonne source | S8 | `S8_hybrid_router.py`, `S10_capstone.py` |
| **KPI-03** | **0 fuite** : aucune réponse issue d'une note interdite au rôle, pour chaque rôle | S9 | `S9_access_control.py`, `S10_capstone.py` |

Ce qui n'est **pas** un KPI : « nombre de questions par jour » (métrique de vanité).
