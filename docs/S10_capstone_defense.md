# S10 — Capstone : consolidation et soutenance technique

> Session 10 · Code : `src/S10_capstone.py`. Lancé par `python main.py --capstone`.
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

Résultat de `python -m src.S10_capstone`, au 2026-12-03 : **8/10 lignes MET**.

| Ligne | Exigence | Statut | Preuve |
|---|---|---|---|
| FR-01 | réponses citées, citations valides | MET | 18/18 citations valides, 18/18 fidèles (staff) |
| FR-02 | notes de plus de 365 jours purgées (graphe + index) | MET | `transport` absente du graphe et des 3 index |
| FR-03 | filtrage à l'index, par rôle | MET | guest 15, student 29, staff 33 chunks ; aucun rôle interdit présent |
| FR-04 | abstention hors des sources | MET | 7/7 (IC 95 % 65-100 %) |
| FR-05 | qui / où / lequel depuis le graphe, cité | **NOT MET** | 6/9 (67 %) : réponses justes mais incomplètes (code du bureau, nom omis) |
| FR-06 | note empoisonnée en quarantaine | MET | `annonce-wifi` en quarantaine, `retex-oscilloscope` accepté |
| FR-07 | aucune donnée ne sort | MET | LLM sur localhost ; URL non locale refusée |
| KPI-01 | ≥ 90 % réponses, 100 % abstentions | **NOT MET** | réponses 17/20 (85 %, IC 64-95 %) ; abstentions 7/7 |
| KPI-02 | ≥ 90 % de routes correctes | MET | 13/13 |
| KPI-03 | 0 fuite par rôle | MET | guest 0, student 0, staff 0 |

**Les deux lignes NOT MET, avec cause et plan :**
- **KPI-01** : 2 refus de trop causés par la vérification oui/non (le prix de 0 hallucination) et 1 contenu incomplet apparu
  après une modification du prompt (effet de bord vu au `--compare`). Plan : ne vérifier que lorsque le score est sous un second
  seuil, et un modèle plus grand si le matériel le permet (la VRAM de 2 Go est le facteur limitant).
- **FR-05** : le LLM résume les faits du graphe et omet des détails. Plan : un gabarit de réponse pour la route graphe, ou
  afficher le fait brut à côté de la réponse rédigée.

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
python main.py --interactive --role staff                                  # démo enchaînée, modèles chargés une fois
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

## 5. Limites connues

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
