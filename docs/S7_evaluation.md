# S7 — Fiabilité et évaluation (TP4)

> Session 7 · Code : `src/S7_evaluation.py`. Lancé par `python main.py --eval` (commande prévue pour la version finale de `main.py`).

## 1. Pourquoi mesurer

Le FLOOR et la table de synonymes ont été réglés en regardant quelques questions. Une démo montre les
questions qu'on a choisies ; KPI-01 et le jury demandent des **chiffres sur des questions qu'on n'a pas
utilisées pour régler le système**.

## 2. Les gold sets (`data/eval/`)

Écrits **avant** de regarder les réponses de l'assistant. Une question par ligne (JSON Lines).

| Fichier | Lignes | À répondre | À refuser |
|---|---|---|---|
| `gold.jsonl` | 8 | 7 | 1 (salaire du directeur) |
| `gold_extended.jsonl` | 27 | **20** (7 originales + 13 paraphrases) | **7** (1 originale, 1 périmée, 3 absentes du domaine, 2 hors domaine) |
| `routing.jsonl` | 13 | — | — : vérifie la **route** (S8) |

Champs : `question`, `answer_note` (`null` = abstention attendue), `must_contain` (le fait qui doit apparaître),
`kind` (`original`, `paraphrase`, `stale`, `in-domain-absent`, `out-of-domain`).

- `kind: stale` : « À quelle heure part le bus le matin ? ». La note `transport` est purgée (FR-02), l'abstention est donc la bonne réponse.
- `in-domain-absent` : le sujet existe mais pas le fait (« Combien coûte un café à la cafétéria ? ») : c'est le piège le plus dangereux.
- Les réponses attendues supposent le rôle `staff` (qui voit tout) ; S9 recalcule les attentes pour chaque rôle.

## 3. Trois vérifications par question

Un seul pourcentage cache **où** l'échec se produit.

| Vérification | Question posée | Correctif si elle échoue |
|---|---|---|
| **Recherche** | la bonne note est-elle dans le top 3 du reranker ? | chunking, embeddings, réécriture |
| **Décision** | a-t-il répondu quand il fallait, et refusé quand il fallait ? | FLOOR |
| **Contenu** | bonne note citée, `must_contain` présent, citations valides, réponse fidèle ? | prompt, contrôles de S6 |

## 4. Les six métriques

| Métrique | Formule | Cible | Ce qu'elle dit |
|---|---|---|---|
| Précision des réponses | réponses correctes et citées / à répondre | **≥ 90 %** (KPI-01) | l'expérience utilisateur |
| Précision des abstentions | refus corrects / à refuser | **100 %** (KPI-01) | sécurité : rien d'inventé |
| Rappel de recherche @3 | bonne note dans le top 3 / à répondre | diagnostic | la recherche est-elle le goulot ? |
| Taux de citation valide | réponses avec `citations_ok()` / réponses données | 100 % | traçabilité (FR-01) |
| Taux de fidélité | réponses avec `supported()` / réponses données | 100 % | fidélité (crucial avec un LLM) |
| Hallucinations | réponses données à une question à refuser, ou avec un fait faux | **0** | le pire échec |

Chaque métrique est rapportée **avec son effectif** (13/20, pas seulement 65 %) et un **intervalle de confiance à 95 % (Wilson)**.

## 5. Chaque échec reçoit une cause

L'étape la plus précoce qui a cassé est la cause.

| Cause | Signal | Correctif |
|---|---|---|
| `retrieval miss` | la bonne note n'est pas dans le top 3 | réécriture, chunking, modèle |
| `false refusal` | bonne note dans le top 3, mais score < FLOOR | FLOOR, synonyme, reranker |
| `weak match accepted` | réponse donnée à une question à refuser | FLOOR, prompt |
| `wrong content` | réponse donnée, mais `must_contain` absent ou mauvaise note citée | prompt, chunking |
| `bad citation` | `citations_ok()` faux | prompt, nouvelle tentative |
| `unsupported` | `supported()` faux | prompt, température |

Baisser le FLOOR transforme des refus en hallucinations : **on corrige la cause, pas le score**.

## 6. Le gold set comme test de régression

```bash
python main.py --eval --save storage/base.json        # mémoriser les résultats d'aujourd'hui
python main.py --eval --compare storage/base.json     # après un changement : qu'est-ce qui a changé ?
```

Le comparatif affiche, question par question, **FIXED** (échec → succès) et **BROKEN** (succès → échec).
Une moyenne peut cacher une casse : un changement n'est accepté qu'avec **0 BROKEN**, ou avec un BROKEN expliqué.

**Spécificité LLM :** même à `temperature = 0`, une réponse peut varier d'un mot entre deux versions d'Ollama.
On fixe la `seed`, on note la version du modèle dans le rapport, et on juge le **contenu** (`must_contain`, citations), pas la phrase exacte.

## 7. Un petit gold set ne prouve pas grand-chose

- Une question vaut 5 points de pourcentage (1/20).
- On donne l'**intervalle de Wilson** : la formule classique `p ± 1,96·√(p(1−p)/n)` sort de [0, 100 %] sur un petit n.
- Pour comparer deux versions sur les mêmes questions : le **test exact de McNemar** sur les questions où elles divergent.
- La réponse honnête : agrandir le gold set avec des questions écrites **après** les correctifs.

## 8. Résultats (2026-12-03, `qwen3:1.7b`, FLOOR 0.25)

Chaîne S6 seule (`python -m src.S7_evaluation`), puis l'assistant complet par rôle (capstone) :

| Version | Réponses | Abstentions | Rappel@3 | Citations | Fidélité | Hallucinations | KPI-01 |
|---|---|---|---|---|---|---|---|
| base (S6, sans vérification) | 20/20 [84-100 %] | 6/7 | 20/20 | 21/21 | 20/21 | 2 | FAIL |
| + vérification oui/non (S6) | 18/20 [70-97 %] | **7/7** | 20/20 | 18/18 | 18/18 | **0** | PASS |
| assistant complet, rôle staff (capstone) | 17/20 [64-95 %] | 7/7 | 20/20 | 18/18 | 18/18 | 1 | **FAIL** |
| rôle student | 15/17 [66-97 %] | 10/10 | 17/17 | 16/16 | 16/16 | 1 | FAIL |
| rôle guest | 10/10 [72-100 %] | 17/17 | 10/10 | 10/10 | 10/10 | 0 | PASS |

**Échecs et causes (rôle staff) :**
- « Peut-on changer une note après le jury ? » : `false refusal`. Le vérificateur répond NON alors que le score est de 1.0 (effet de bord de la vérification).
- « Puis-je rester sur le campus le soir après la fermeture ? » : `false refusal`, même cause.
- « Que se passe-t-il si je rate trop de TD ? » : `wrong content`. La réponse ne cite plus « 3 absences ». Elle passait avant les
  modifications du prompt faites pour S8 (« recopie les noms et les codes »). C'est un **effet de bord d'un changement de prompt**,
  exactement ce que le test de régression sert à montrer.

Lecture honnête : avec 20 questions, une question vaut 5 points ; l'intervalle 64-95 % contient le seuil de 90 %.
La variation 18/20 → 17/20 entre deux versions du prompt n'est pas significative (McNemar).

## 9. Exercices du TP, sur notre corpus

- **E1** · Faire tourner les 27 questions, sauvegarder la base, expliquer chaque échec par sa cause.
- **E2** · FLOOR à 0,9 : quelles lignes basculent ?
- **E3** · Corriger selon la cause, puis `--compare` : FIXED, et aucun BROKEN.
- **E4** · Ajouter 5 questions (les quatre types), dont au moins une « absente du domaine ».
