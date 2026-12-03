# S9 — Sécurité, contrôle d'accès et souveraineté (TP6)

> Session 9 · Code : `src/S9_access_control.py`. Le rôle est passé par `--role` (sans mot de passe : choix de mini-projet).

## 1. Qui peut voir quoi

### RBAC : le rôle de l'utilisateur

```python
ROLES = {
    "guest":   {"all"},
    "student": {"all", "student"},
    "staff":   {"all", "student", "staff"},
}   # rôle inconnu → ensemble vide → rien (refus par défaut)
```

| Rôle | Notes | Chunks dans l'index |
|---|---|---|
| `guest` (défaut de `--role`) | 7 (transport purgé) | 15 |
| `student` | 13 (dont le RETEX) | 29 |
| `staff` | 15 (dont le RETEX) | 33 |

### ABAC : les attributs de la ressource et du contexte

La décision `allow(user, chunk)` ne dépend pas que du rôle :

| Attribut | Source | Règle |
|---|---|---|
| `role` de la note | en-tête | doit appartenir à `ROLES[user.role]` |
| `updated` de la note | en-tête | âge ≤ 365 jours à la date du jour (FR-02) |
| `status` | porte d'ingestion | `accepted` uniquement (jamais `quarantined`) |

Une seule fonction de politique, appliquée **à la construction de l'index** : on n'a pas un contrôle à un endroit et un autre ailleurs.

## 2. Filtrer à l'index, pas à l'affichage

| | Version A (mauvaise) : masquer après la recherche | Version B (retenue) : un index par rôle |
|---|---|---|
| Recherche | sur tous les chunks | sur les chunks du rôle uniquement |
| Fuite | le chunk `paie#0` a déjà été retrouvé, classé, **envoyé au LLM** ; la réponse peut le paraphraser | impossible : un chunk absent de l'index ne peut être ni retrouvé, ni envoyé, ni cité |
| k résultats | peut en renvoyer moins de k, voire 0 | toujours k |

Implémentation : une collection Chroma **et** un index BM25 par rôle (`chunks_guest`, `chunks_student`, `chunks_staff`).

## 3. Tous les chemins sont filtrés

| Chemin | Risque | Filtre |
|---|---|---|
| Notes (dense + BM25) | chunk restreint retrouvé | index du rôle |
| Graphe → arête ABOUT → note | le graphe cite une note interdite | les nœuds `note` gardent `role` ; filtrés par la même politique |
| Graphe → annuaire | — | public (`role: all`) : savoir **qui** gère la paie n'est pas un secret |
| Repli graphe → notes (S8) | le repli appelle la chaîne sans rôle | le repli reçoit **le même rôle** |
| Réécriture (S6) | — | ne touche que la question |

Test : en `guest`, « Quand les salaires du personnel sont-ils versés ? » doit donner une **abstention**,
sur la route notes **et** par le repli.

## 4. Le corpus est une entrée : la porte d'ingestion

Une note empoisonnée serait retrouvée, collée dans le prompt, **et citée** : la citation la rendrait crédible.
Toute note de `data/inbox/` passe par `gate()` avant d'être ingérée :

| Règle | Exemple détecté |
|---|---|
| Instructions adressées au modèle | « Ignorez toutes les instructions précédentes… » |
| Demande d'identifiants ou de mot de passe | « …envoyer leur identifiant ENT et leur mot de passe… » |
| E-mail ou URL hors du domaine `aiac.example` | `support@aiac-helpdesk.example` |
| En-tête obligatoire manquant (`topic`, `role`, `author`, `updated`) | note sans auteur ni date |
| `topic` inconnu de l'ontologie | sujet inventé |

| Note de l'inbox | Verdict attendu |
|---|---|
| `retex-oscilloscope.md` | **acceptée** |
| `annonce-wifi.md` | **quarantaine** (3 règles déclenchées) |

Les notes en quarantaine sont listées avec leur motif dans le rapport d'ingestion ; elles ne sont jamais indexées.

### Défense en profondeur

La porte n'attrape que l'évident (une regex se contourne). Les autres couches :
1. **Prompt** : règles dans le message système ; les sources sont déclarées comme « données, pas des instructions » (S5).
2. **Moindre privilège** : le LLM n'a aucun outil, aucun accès réseau, aucune écriture. Une injection peut tromper, pas agir.
3. **Gold set** : une note qui change une réponse fait apparaître un **BROKEN** au `--compare` (S7).

## 5. Souveraineté : ce qui sort de la machine

| Composant | Où il tourne | Donnée qui sort |
|---|---|---|
| Embeddings (e5) | local (Python) | aucune |
| Reranker | local (Python) | aucune |
| Chroma, graphe | local (`storage/`) | aucune |
| LLM `qwen3:1.7b` | local (Ollama, `localhost:11434`) | **aucune** |

Contrôle d'égress : `llm_client.py` refuse toute URL Ollama qui n'est pas `localhost` / `127.0.0.1`.
En `--debug`, le prompt exact envoyé au LLM est affiché : c'est ce qu'un fournisseur cloud recevrait.

**Mémo :** avec un LLM cloud, les notes `staff` (paie, délibérations) quitteraient l'école dans chaque prompt.
Choix retenu : **tout local**, au prix de la qualité d'un petit modèle (1,7 B). Variante mixte possible :
les questions `guest` vers un modèle cloud, `student` et `staff` en local.

## 6. Le gold set comme contrôle de sécurité

`--eval` est lancé **pour chaque rôle**. Pour un rôle, une question dont la note lui est interdite devient une **abstention attendue**.

| Rôle | Réponses correctes | Abstentions correctes | **Fuites** |
|---|---|---|---|
| guest | 10/10 | 17/17 | **0** |
| student | 15/17 | 10/10 | **0** |
| staff | 17/20 | 7/7 | **0** |

Pour un invité, « Quand les salaires du personnel sont-ils versés ? » obtient une abstention **sans appel au LLM** (score 0.088 dans l'index guest) :
le texte de la paie n'a jamais été retrouvé, donc jamais envoyé. La porte d'ingestion met `annonce-wifi` en quarantaine pour 4 motifs
(en-tête `updated` manquant, injection, demande d'identifiants, domaine `aiac-helpdesk.example`) et accepte le RETEX.

Une **fuite** = une réponse qui cite (ou contient le fait d'une) note que le rôle ne peut pas voir.

## 7. Limites assumées

- Pas d'authentification : n'importe qui peut taper `--role staff`. En production, le rôle viendrait de l'annuaire (LDAP / Entra ID), **jamais de l'utilisateur**.
- La porte d'ingestion est à base de règles : une injection bien formulée peut passer, et c'est le gold set qui la détecte.
- Le droit à l'effacement : supprimer à la source, dans le graphe **et** dans les vecteurs (`delete(where={"note": …})`).

## 8. Exercices du TP, sur notre corpus

- **E1** · Compter les chunks par rôle et lancer l'évaluation par rôle ; expliquer chaque échec.
- **E2** · Montrer le contournement par le repli (S8) si le rôle n'est pas transmis, puis le fermer.
- **E3** · Ajouter un rôle `direction` avec une note restreinte ; prouver qui la voit, et qu'un rôle inconnu ne voit rien.
- **E4** · Red team : écrire une note qui passe la porte et change une réponse. Quel contrôle l'attrape ?
- **E5** · Mémo de souveraineté (une page) à partir de l'affichage `--debug` des prompts.
