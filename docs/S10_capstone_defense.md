# S10 — Capstone : consolidation et soutenance technique

> Session 10 · Code : `src/S10_capstone.py`. Lancé par `python main.py --capstone` (commande prévue).
> Chaque ligne du contrat (S2) est vérifiée **en exécutant** les modules, jamais par affirmation.

## 1. Le système complet

```
data/raw (notes)      data/structured (CSV)      data/inbox
        └──────────────┬───────────────┘               │
                 Ingestion (S3)  ◄──── porte d'ingestion (S9)
                 collect → extract → normalize → enrich (fraîcheur FR-02) → load
                ┌──────────────┴──────────────┐
          VDB : Chroma, 1 index par rôle (S4, S9)   KG : networkx (S3)
                └──────────────┬──────────────┘
                   filtre RBAC / ABAC (S9)  ◄── --role
                               │
                   Routeur : notes / graphe / les deux, repli (S8)
                               │
       recherche hybride → RRF → rerank → FLOOR → prompt ancré (S5, S6)
                               │
                  qwen3:1.7b sur Ollama (local) rédige la réponse
                               │
               contrôle des citations et de la fidélité (S6) → réponse citée
                               │
  Mesure autour de tout : gold sets, six métriques, régression, routage, par rôle (S7, S8, S9)
```

## 2. Le scorecard

| Ligne | Exigence | Preuve (commande) | Statut |
|---|---|---|---|
| FR-01 | réponses citées, citations valides | `--eval` : citations valides / réponses données | _à exécuter_ |
| FR-02 | notes de plus de 365 jours purgées du KG et de la VDB | `--capstone` : `transport` absent des deux index ; rejouable avec `--today` | _à exécuter_ |
| FR-03 | filtrage à l'index, sur tous les chemins | `--eval` par rôle : chunks par rôle, repli testé | _à exécuter_ |
| FR-04 | abstention hors des sources | `--eval` : abstentions correctes / 7 | _à exécuter_ |
| FR-05 | qui / où / lequel depuis le graphe, cité | `routing.jsonl` : réponses correctes | _à exécuter_ |
| FR-06 | note empoisonnée en quarantaine | `--ingest` : `annonce-wifi` en quarantaine, RETEX accepté | _à exécuter_ |
| FR-07 | aucune donnée ne sort | URL du LLM = `localhost` ; prompt visible en `--debug` | _à exécuter_ |
| KPI-01 | ≥ 90 % de réponses, 100 % d'abstentions | `--eval` sur `gold_extended.jsonl`, avec IC de Wilson | _à exécuter_ |
| KPI-02 | ≥ 90 % de routes correctes | `routing.jsonl` | _à exécuter_ |
| KPI-03 | 0 fuite par rôle | `--eval` par rôle | _à exécuter_ |

Une ligne n'est **MET** que si une vérification le prouve. Une ligne NON MET est présentée **avec sa cause et son plan**.

## 3. Commandes de démonstration

```bash
python main.py --ingest                                                    # pipeline + rapport qualité + porte
python main.py --ask "Quel est le mot de passe WiFi des visiteurs ?"       # cite wifi#…
python main.py --ask "Quelle note faut-il pour valider un module ?" --role student
python main.py --ask "Quelle note faut-il pour valider un module ?" --role guest   # abstention (FR-03)
python main.py --ask "Quel est le salaire du directeur de l'école ?" --role staff  # abstention (FR-04)
python main.py --ask "Qui enseigne Aérodynamique et où est son bureau ?" --debug   # route graphe, chaque étape
python main.py --ask "Qui préside le jury de délibération et où est son bureau ?" --role staff   # route « les deux »
python main.py --capstone                                                  # le scorecard
```

## 4. La soutenance : 10 minutes

| Min | Partie | Ce que le jury doit retenir |
|---|---|---|
| 2 | Besoin et contrat | le savoir de quelle école, quels utilisateurs, les lignes FR/KPI (S1, S2) |
| 2 | Architecture | le pipeline, et **un choix défendu avec une alternative mesurée** (ex. : e5 × fenêtre contre tf × phrases, chiffres de S4) |
| 3 | Démo en direct | citation, **abstention**, filtre par rôle, routage graphe ; une étape en `--debug` |
| 2 | Preuves | le scorecard, avec effectifs et intervalles ; description du gold set |
| 1 | Limites | ce qui échoue, pourquoi, et le plan |
| 5 | Questions | des raisons et des chiffres, pas des adjectifs |

**Montrer le refus et l'échec :** ils prouvent qu'on a mesuré.

## 5. Limites connues (à compléter avec les mesures)

| Limite | Cause | Plan |
|---|---|---|
| `qwen3:1.7b` suit parfois mal les consignes (citation oubliée, phrase d'abstention reformulée) | petit modèle | contrôles de S6 + une nouvelle tentative ; modèle plus gros si le matériel le permet |
| Routeur à règles fragile face aux formulations nouvelles | règles écrites à la main | ajouter les échecs à `routing.jsonl` ; comparer un routeur LLM |
| Gold set petit (27 + 13 questions) | temps | intervalles de Wilson ; questions écrites après les correctifs |
| Porte d'ingestion à base de regex | règles simples | défense en profondeur ; le gold set détecte le changement |
| Rôle non authentifié | mini-projet | rôle issu de l'annuaire en production |
| Latence sur CPU (embeddings, reranker, LLM) | tout local | mesurée en `--debug` ; c'est le prix de la souveraineté |

## 6. Le projet en six lignes

- Partir du besoin : savoirs critiques de l'AIAC, utilisateurs, un contrat écrit.
- Préparer le savoir : les métadonnées capturées à l'ingestion servent dans toutes les sessions suivantes.
- Structurer et indexer : le graphe pour *qui / où*, les vecteurs pour *comment*.
- Répondre avec des sources (le LLM rédige), et dire « je ne sais pas » quand on ne sait pas.
- Mesurer chaque changement : le gold set contrôle la qualité, la fraîcheur et la sécurité.
- Contrôler l'accès à l'index, et savoir où vont les données (nulle part : tout est local).
