# S1 — Le savoir de l'AIAC, et ce qu'un système peut en contenir

> Session 1 · Foundations I. Pas de code : cette fiche cadre le problème et le corpus.

## 1. Le problème

À l'AIAC, les réponses aux questions de tous les jours (mot de passe WiFi, règles d'examen,
date de versement des bourses, bureau d'un enseignant…) sont dispersées : affichages,
ENT, e-mails de la scolarité, et surtout la mémoire de quelques personnes. Les mêmes
questions arrivent chaque semaine à la scolarité, au support informatique et aux enseignants.

**Objectif :** un assistant qui répond en quelques secondes, **à partir de sources approuvées
uniquement**, qui **cite sa source** et qui **dit « je ne sais pas »** quand la réponse n'y est pas.
La réponse est rédigée par un LLM local (`qwen3:1.7b` via Ollama) ; tout le reste est en Python.

## 2. Données, information, savoir : sur un exemple AIAC

| Niveau | Exemple |
|---|---|
| Donnée | `12/20` |
| Information | « Un module est validé avec une note supérieure ou égale à 12/20. » (`examens.md`) |
| Savoir | « J'ai 10,5 en Aérodynamique : je passe le rattrapage, pas besoin de reprendre le module. » |

Le système stocke et retrouve de l'**information** ; le savoir reste chez l'utilisateur qui l'applique.
Un RAG ne capture donc qu'**une partie** du savoir de l'école.

## 3. Explicite, implicite, tacite : ce que notre corpus contient

| Type | À l'AIAC | Le système peut-il le tenir ? |
|---|---|---|
| **Explicite** (écrit) | les 15 notes de `data/raw/`, les CSV de `data/structured/` | **Oui** : c'est le corpus |
| **Implicite** (réel mais pas encore écrit) | l'astuce du technicien sur l'oscilloscope qui affiche « Self-test failed » | **Oui, avec effort** : on l'externalise en note RETEX (`data/inbox/retex-oscilloscope.md`, Session 8) |
| **Tacite** (dans la tête, difficile à dire) | savoir quel jury sera indulgent, « sentir » qu'un étudiant décroche | **Non** : le système ne doit pas prétendre le contenir |

## 4. Le modèle SECI : ce que l'assistant automatise

| Mode SECI | Rôle de l'assistant |
|---|---|
| Socialisation (tacite → tacite) | aucun : mentorat, stages, discussions entre étudiants |
| Externalisation (tacite → explicite) | **aide** : format de note RETEX, porte d'ingestion |
| **Combinaison** (explicite → explicite) | **automatise** : recherche + synthèse sur notes et graphe ← *ce qu'on construit* |
| Internalisation (explicite → tacite) | **aide** : des réponses rapides accélèrent l'apprentissage |

## 5. Le cycle de vie du savoir → une exigence système par étape

| Étape | Exigence dans le projet | Où |
|---|---|---|
| Créer / capturer | une note RETEX passe par la porte d'ingestion | S8, S9 |
| Organiser / structurer | en-têtes `topic`, `role`, `updated` ; ontologie | S3 |
| Stocker / retrouver | graphe de connaissances (KG) + base vectorielle (VDB) | S3, S4 |
| Partager / appliquer | réponse citée, filtrée par rôle | S5, S6, S9 |
| Maintenir / retirer | contrôle de fraîcheur et purge des notes périmées | S3, S10 (FR-02) |

## 6. Où vit le savoir dans une vraie école, et ce que l'on prend

| Silo réel | Exemple | Dans le projet |
|---|---|---|
| Règlements, guides (documents) | règlement des examens, guide de l'étudiant | notes `data/raw/*.md` |
| ENT, portail | calendrier, réservation de salles | cité dans les notes, non connecté |
| Annuaire / SI de scolarité (structuré) | personnels, bureaux, filières, modules | `data/structured/*.csv` → KG |
| Tickets du support | incidents récurrents | non ingéré (hors périmètre) |
| Personnes | techniciens, secrétariat | RETEX seulement (`data/inbox/`) |

## 7. Les utilisateurs

- **Étudiants** (principal) : examens, absences, stages, bourses, laboratoires, vie du campus.
- **Personnel** (enseignants et administration) : tout ce que voient les étudiants, plus la paie et les délibérations.
- **Visiteurs** (invités, candidats, parents) : informations publiques uniquement.

Ces trois publics deviennent les trois rôles du système (`guest`, `student`, `staff`), voir S2 et S9.

## 8. Les quatre idées qui structurent tout le projet

1. **Retrouver** dans les notes (le *comment*) **et** dans le graphe (le *qui / où / lequel*).
2. **S'ancrer** uniquement dans ce qui a été retrouvé : le LLM rédige, il n'invente pas.
3. **Citer** la source de chaque réponse.
4. **S'abstenir** quand la réponse n'est pas dans les sources.

> **Note :** tout le contenu de `data/` est **fictif** (noms, règlements, chiffres). Il est construit
> pour l'exercice et ne représente pas l'administration réelle de l'école.
