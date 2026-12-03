# S6 — Architecture RAG II : traçabilité, abstention et patterns avancés (TP3, partie 2)

> Session 6 · Code : `src/S6_traceability.py`, appelé par la chaîne de `S5_rag_chain.py`.

## 1. Pourquoi chaque réponse cite sa source

**Vérifier** (l'utilisateur contrôle en un clic) · **avoir confiance** · **déboguer** (quel chunk a produit l'erreur ?) · **gouverner** (quelle note réviser ?).

### Format des citations

| Source | Format | Exemple |
|---|---|---|
| Chunk d'une note | `[source: <note>#<n>]` | `[source: examens#2]` |
| Fait du graphe | `[graph: <fichier>.csv]` | `[graph: contacts.csv, salles.csv]` |

La citation pointe vers **la phrase** (le chunk), pas seulement vers le document.

## 2. Contrôler les citations du LLM

Un LLM peut inventer un identifiant, ou n'en citer aucun. Après chaque génération :

```python
def citations_ok(answer, sent_ids):
    cited = ids cités dans la réponse          # regex sur [source: …] et [graph: …]
    return bool(cited) and cited <= sent_ids    # au moins une, et uniquement des sources envoyées
```

| Réponse du LLM | Verdict |
|---|---|
| « … 12/20 [source: examens#2] » (examens#2 envoyé) | acceptée |
| « … 12/20 [source: examens#9] » (jamais envoyé) | **rejetée** |
| « … 12/20 » (aucune citation) | **rejetée** |
| phrase d'abstention exacte | acceptée comme abstention (pas de citation attendue) |

Réponse rejetée → **une** nouvelle tentative avec un rappel de la consigne, puis abstention. Le nombre d'essais est borné.

## 3. Une citation n'est pas une preuve

Avec le FLOOR désactivé (`FLOOR = 0`), la question « Quel est le salaire du directeur de l'école ? » peut
obtenir : « Les questions sur le salaire sont à adresser au service des ressources humaines. [source: paie#3] ».
Fluide, citée, source réelle… et **ne répond pas à la question**.

Quatre vérifications sur toute réponse :

| Vérification | Question | Comment |
|---|---|---|
| Citée | y a-t-il une source ? | `citations_ok()` |
| Réelle | la source a-t-elle été envoyée au LLM ? | `citations_ok()` |
| Fidèle | la réponse ne dit-elle que ce que dit la source ? | `supported()` (ci-dessous) |
| Pertinente | la source répond-elle à **cette** question ? | FLOOR sur le score du reranker |

### Fidélité d'une réponse **rédigée** (abstractive)

Le contrôle du cours (« le texte de la réponse est identique au chunk ») ne marche que pour une réponse
extractive. Pour notre LLM, `supported()` vérifie que **chaque nombre, heure, code ou e-mail** de la
réponse (`12/20`, `8:30`, `aiac@2026`, `D-210`) apparaît dans au moins une source citée. C'est peu coûteux,
déterministe, et ça attrape la pire hallucination : un chiffre inventé. En S7, le contrôle
`must_contain` du gold set le complète.

## 4. Hallucination dans un RAG : quatre causes

| Cause | Exemple AIAC | Où on la corrige |
|---|---|---|
| Échec de recherche | « code internet des invités » ne retrouve pas `wifi` | réécriture (§6), dense (S4) |
| Correspondance faible acceptée | « salaire du directeur » → `paie#3` | FLOOR (§5) |
| Génération infidèle | le LLM écrit « 10/20 » au lieu de « 12/20 » | prompt (S5), `supported()` |
| Corpus périmé | horaires de la navette de 2025 | purge FR-02 (S3, S10) |

Seule la troisième est la faute du modèle. Dans un RAG, la plupart des hallucinations sont des problèmes de **recherche et de données**.

## 5. Abstention : le FLOOR

Si le meilleur score du reranker est **inférieur au FLOOR**, on renvoie la phrase d'abstention
**sans appeler le LLM** : peu coûteux, déterministe, testable. C'est FR-04 dans le code.
La règle 3 du prompt est un second filet, pour le cas où le LLM reçoit des sources qui ne répondent pas.

```
ABSTAIN = "Je ne sais pas - cette information n'est pas dans mes sources."
```

### Choisir le FLOOR à partir de mesures (`try_floors()`)

On balaie les valeurs de 0 à 1 sur `gold_extended.jsonl` et on compte, pour chacune, les réponses
correctes et les abstentions correctes.

| FLOOR | Réponses correctes / 20 | Abstentions correctes / 7 |
|---|---|---|
| 0.0 | _à mesurer_ | |
| 0.1 … 0.9 | _à mesurer_ | |

- **Bande de fonctionnement :** _à mesurer_ (de la plus haute « mauvaise » question à la plus basse « bonne »).
- **Valeur retenue :** _à mesurer_, avec sa **marge**.
- **Trop bas :** de mauvaises réponses arrivent aux utilisateurs. **Trop haut :** des refus inutiles, et les gens cessent d'utiliser l'outil.
- Les coûts ne sont pas symétriques : une mauvaise réponse sur un examen ou une bourse coûte plus qu'un refus.
  Le contrat exige **100 % d'abstentions correctes** (KPI-01) : en cas de doute, on penche vers le refus.

Un refus utile indique quel service contacter : c'est le graphe (S8) qui le fournit.

## 6. Patterns avancés : utiles seulement s'ils corrigent un échec mesuré

| Pattern | Corrige | Dans le projet |
|---|---|---|
| **Réécriture de la question** (table de synonymes) | échecs de vocabulaire | **oui** : `rewrite()` |
| Décomposition (une question → plusieurs étapes) | questions composées *qui… et où…* | **oui, via le graphe** (S8) |
| Une nouvelle tentative si le score est sous le FLOOR (style CRAG) | échec de recherche | **oui** : réécrire, chercher à nouveau, puis s'abstenir (une seule fois) |
| Vérification par un second LLM | infidélité | non : qwen3:1.7b jugerait mal, et le coût double |
| HyDE, RAG conversationnel | — | non : aucun échec de ce type dans notre gold set |

### Table de synonymes (point de départ, à faire évoluer selon les échecs de S7)

```python
SYNONYMS = {
    "internet": "wifi", "code": "mot de passe", "invités": "visiteurs",
    "bus": "navette", "jury": "délibération", "payé": "salaire versé",
    "argent": "versées", "rate": "absences", "maladie": "certificat médical",
}
```

Une règle qui aide une question peut en casser une autre : **on relance le gold set après chaque règle** (S7).

## 7. Exercices du TP, sur notre corpus

- **E1** · FLOOR à 0 : quelle réponse est fausse ? Lui appliquer les quatre vérifications.
- **E2** · Défendre un FLOOR : bande, valeur, marge. Quelle nouvelle question la casserait ?
- **E3** · Hors gold : « Combien coûte un café à la cafétéria ? », « Qui contacter pour une bourse ? ». Le comportement est-il le bon ?
- **E4** · Ajouter `rewrite()` : les paraphrases passent-elles ? Le gold set est-il toujours au même niveau ?
- **E5** · `citations_ok()` et `supported()` sur chaque réponse du gold : que faire d'une abstention ?
