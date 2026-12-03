"""S7 (Session 7 / TP4) — Fiabilité et évaluation : noter l'assistant sur un gold set.

Lancer seul :
    python -m src.S7_evaluation                                   # gold étendu, chaîne S6 (notes)
    python -m src.S7_evaluation --gold data/eval/gold.jsonl
    python -m src.S7_evaluation --save storage/base.json          # mémoriser les résultats
    python -m src.S7_evaluation --compare storage/base.json       # régression : FIXED / BROKEN
    python -m src.S7_evaluation --floor 0.9                       # casser le FLOOR, voir les lignes basculer

Trois vérifications par question, pour savoir OÙ l'échec se produit :
    recherche - la bonne note est-elle dans le top 3 du reranker ?
    décision  - a-t-il répondu quand il fallait, refusé quand il fallait ?
    contenu   - bonne note citée, fait attendu présent, citations valides, réponse fidèle ?
Voir docs/S7_evaluation.md.
"""
import argparse
import json
import math
import sys
from pathlib import Path

from src import config
from src.S4_vector_index import load_gold
from src.S6_traceability import cited_notes
from src.utils import key, style

# ---------------------------------------------------------------- statistiques
def wilson(k, n, z=1.96):
    """Intervalle à 95 % d'une proportion : ce que vaut un score sur n questions."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(base, new):
    """Test exact de McNemar sur les questions où deux versions divergent (p bilatéral)."""
    b = sum(1 for q in base if q in new and base[q] and not new[q])
    c = sum(1 for q in base if q in new and not base[q] and new[q])
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


# ---------------------------------------------------------------- une question -> un verdict
def _norm(text):
    """Comparaison tolérante : casse, accents, apostrophe typographique, 8h30 = 8:30."""
    import re
    return re.sub(r"(\d)\s*h\s*(\d\d)", r"\1:\2", key(text.replace("’", "'")))


def judge(row, result, allowed_notes=None):
    """Les trois vérifications et une cause. allowed_notes : les notes visibles par le rôle (S9)."""
    expected = row.get("answer_note")
    if expected and allowed_notes is not None and expected not in allowed_notes:
        expected = None                     # le rôle ne peut pas la voir : l'abstention est la bonne réponse
    answered = not result["abstained"]
    text = result["text"]
    v = {"question": row["question"], "kind": row.get("kind", ""), "expected": expected,
         "answered": answered, "text": text, "score": result.get("score"), "route": result.get("route"),
         "retrieval": (expected in result.get("top_notes", [])) if expected else None,
         "right_note": None, "must": None, "citations_ok": result.get("citations_ok"),
         "supported": result.get("supported"), "leak": False}
    if answered:
        cites = cited_notes(text)
        v["right_note"] = (expected in cites) if expected else None
        must = row.get("must_contain")
        v["must"] = (_norm(must) in _norm(text)) if (must and expected) else None
        if allowed_notes is not None:
            v["leak"] = bool(cites - set(allowed_notes))
    if expected:
        v["correct"] = answered and v["right_note"] and v["must"] is not False and bool(v["citations_ok"])
    else:
        v["correct"] = not answered
    v["hallucination"] = answered and (expected is None or v["supported"] is False or v["must"] is False)
    v["cause"] = None if v["correct"] else _cause(v, result)
    return v


def _cause(v, result):
    """L'étape la plus précoce qui a cassé."""
    if v["expected"] is None:
        return "weak match accepted"
    if not v["answered"]:
        if not v["retrieval"]:
            return "retrieval miss"
        return "citation rejected" if result.get("reason") == "citations invalides" else "false refusal"
    if not v["right_note"]:
        return "wrong note"
    if v["must"] is False:
        return "wrong content"
    return "bad citation"


# ---------------------------------------------------------------- un gold set -> six métriques
def evaluate(gold, answer_fn, allowed_notes=None, progress=True):
    rows = []
    for i, row in enumerate(gold, 1):
        result = answer_fn(row["question"])
        v = judge(row, result, allowed_notes)
        rows.append(v)
        if progress:
            print(f"  [{i:>2}/{len(gold)}] {'ok ' if v['correct'] else 'ÉCHEC'} {row['question']}", file=sys.stderr)
    return rows, metrics(rows)


def metrics(rows):
    to_answer = [r for r in rows if r["expected"]]
    to_refuse = [r for r in rows if not r["expected"]]
    answered = [r for r in rows if r["answered"]]
    m = {
        "answer_accuracy": (sum(r["correct"] for r in to_answer), len(to_answer)),
        "abstention_accuracy": (sum(r["correct"] for r in to_refuse), len(to_refuse)),
        "retrieval_recall@3": (sum(bool(r["retrieval"]) for r in to_answer), len(to_answer)),
        "citation_rate": (sum(bool(r["citations_ok"]) for r in answered), len(answered)),
        "supported_rate": (sum(bool(r["supported"]) for r in answered), len(answered)),
        "hallucinations": (sum(r["hallucination"] for r in rows), len(rows)),
        "leaks": (sum(r["leak"] for r in rows), len(rows)),
    }
    a, n = m["answer_accuracy"]
    b, nb = m["abstention_accuracy"]
    m["KPI-01"] = (n > 0 and a / n >= 0.90) and b == nb
    return m


def report(rows, m, title="Évaluation"):
    print("\n" + style(f"== {title} ==", "bold"))
    if rows:
        print(style(f"  {'verdict':<7} {'cause':<20} {'score':>6}  question", "grey"))
    for r in rows:
        verdict = style(f"{'ok':<7}", "green") if r["correct"] else style(f"{'ÉCHEC':<7}", "bold", "red")
        score = r["score"] if r["score"] is not None else ""
        print(f"  {verdict} {style(f'{r['cause'] or '':<20}', 'yellow')} {score:>6}  {r['question']}")
    print()
    for name, (k, n) in ((x, m[x]) for x in m if x != "KPI-01"):
        lo, hi = wilson(k, n)
        pct = f"{100 * k / n:.0f} %" if n else "-"
        ci = style(f"[IC 95 % : {100 * lo:.0f}-{100 * hi:.0f} %]", "grey") if n and name not in ("hallucinations", "leaks") else ""
        bad = (name in ("hallucinations", "leaks") and k > 0) or (name not in ("hallucinations", "leaks") and k < n)
        print(f"  {name:<22} {style(f'{k}/{n}', 'yellow' if bad else 'green')} = {pct:>5} {ci}")
    verdict = style("PASS", "bold", "green") if m["KPI-01"] else style("FAIL", "bold", "red")
    print(f"  {'KPI-01':<22} {verdict} {style('(réponses >= 90 % et abstentions = 100 %)', 'grey')}")


# ---------------------------------------------------------------- régression
def save(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({r["question"]: {"correct": r["correct"], "cause": r["cause"], "text": r["text"]}
                                      for r in rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def compare(rows, path):
    """Question par question : FIXED (échec -> succès), BROKEN (succès -> échec)."""
    base = json.loads(Path(path).read_text(encoding="utf-8"))
    changes = []
    for r in rows:
        before = base.get(r["question"])
        if before is None:
            changes.append(("NEW", r))
        elif before["correct"] != r["correct"]:
            changes.append(("FIXED" if r["correct"] else "BROKEN", r))
    print("\n" + style(f"== Régression vs {path} : {len(changes)} changement(s) ==", "bold"))
    colors = {"FIXED": "green", "BROKEN": "red", "NEW": "cyan"}
    for tag, r in changes:
        print(f"  {style(f'{tag:<6}', 'bold', colors[tag])} {r['question']}  {style('(' + (r['cause'] or 'correct') + ')', 'grey')}")
    b, c, p = mcnemar({q: v["correct"] for q, v in base.items()}, {r["question"]: r["correct"] for r in rows})
    print(f"  McNemar exact : {b} cassée(s), {c} corrigée(s), p = {p:.2f}")
    return changes


# ---------------------------------------------------------------- CLI
def default_answer_fn(floor=None):
    """Par défaut : la chaîne de S6 sur toutes les notes (comme lab4 évalue lab3)."""
    from src.S5_rag_chain import demo_retriever
    from src.S6_traceability import answer
    retriever = demo_retriever()
    return lambda q: answer(q, retriever, floor=floor)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gold", default=str(config.EVAL / "gold_extended.jsonl"))
    p.add_argument("--save")
    p.add_argument("--compare")
    p.add_argument("--floor", type=float)
    a = p.parse_args(argv)
    gold = load_gold(a.gold)
    rows, m = evaluate(gold, default_answer_fn(a.floor))
    report(rows, m, f"{Path(a.gold).name}, FLOOR {a.floor if a.floor is not None else config.FLOOR}")
    if a.compare:
        compare(rows, a.compare)
    if a.save:
        save(rows, a.save)
        print(f"\nRésultats sauvegardés dans {a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
