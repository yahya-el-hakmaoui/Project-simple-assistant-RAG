"""S10 (Capstone) — Le scorecard du contrat : chaque ligne FR/KPI de S2, avec sa preuve.

Lancer seul :  python -m src.S10_capstone                      # à la date du jour
               python -m src.S10_capstone --today 2027-06-01   # rejouer plus tard : la fraîcheur dépend de la date

Chaque ligne est vérifiée EN EXÉCUTANT les modules (ingestion, évaluation par rôle, routage),
jamais par affirmation. Une ligne n'est MET que si une vérification le prouve.
Durée : quelques minutes (environ 100 questions passent par le LLM).
Voir docs/S10_capstone_defense.md.
"""
import argparse
import sys

from src import config
from src import S3_ingestion_kg as kg
from src import S9_access_control as acc
from src.S4_vector_index import VectorStore, load_gold
from src.S5_rag_chain import Retriever
from src.S7_evaluation import wilson
from src.S8_hybrid_router import Lexicon, evaluate_routing
from src.utils import age_days, load_notes, style


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f} %, IC 95 % {100 * lo:.0f}-{100 * hi:.0f} %)" if n else "0/0"


# ---------------------------------------------------------------- une fonction par ligne du contrat
def fr01(m):
    c, n = m["citation_rate"]
    s, _ = m["supported_rate"]
    return c == n and s == n, f"{c}/{n} réponses aux citations valides, {s}/{n} fidèles (rôle staff)"


def fr02(today):
    stale = [n["id"] for n in load_notes(config.RAW) + load_notes(config.INBOX, "inbox")
             if (age_days(n["updated"], today) or 0) > config.MAX_AGE_DAYS]
    g = kg.load_graph()
    in_graph = [s for s in stale if kg.find(g, "note", s)]
    in_index = [s for s in stale for r in config.ROLES
                if VectorStore(f"chunks_{r}").col.get(where={"note": s})["ids"]]
    ok = not in_graph and not in_index
    return ok, (f"{len(stale)} note(s) périmée(s) au {today} ({', '.join(stale) or 'aucune'}) ; "
                f"dans le graphe : {in_graph or 'aucune'} ; dans les index : {sorted(set(in_index)) or 'aucune'}")


def fr03(report):
    bad = []
    for role in config.ROLES:
        roles_in_index = {c["role"] for c in VectorStore(f"chunks_{role}").all_chunks()}
        if not roles_in_index <= acc.allowed_roles(role):
            bad.append(f"{role} contient {roles_in_index - acc.allowed_roles(role)}")
    counts = ", ".join(f"{r} {v['chunks']}" for r, v in report["roles"].items())
    return not bad, f"chunks par index : {counts} ; rôles interdits présents : {bad or 'aucun'}"


def fr04(m):
    k, n = m["abstention_accuracy"]
    return k == n, f"abstentions correctes {pct(k, n)} (rôle staff)"


def fr05(routing):
    rows = [r for r in routing if r["expected"] in ("graph", "both")]
    k = sum(r["answer_ok"] for r in rows)
    return k / len(rows) >= 0.9, f"réponses graphe / composées correctes : {pct(k, len(rows))}"


def fr06(report):
    q, a = report["quarantined"], report["accepted"]
    ok = "annonce-wifi" in q and "retex-oscilloscope" in a
    return ok, f"quarantaine : {sorted(q) or 'aucune'} ; acceptées : {a or 'aucune'}"


def fr07():
    rows, refused = acc.egress_report()
    ok = all(local for *_, local in rows) and refused
    return ok, f"LLM sur {config.OLLAMA_URL} ; URL non locale refusée : {refused}"


def kpi01(m):
    a, n = m["answer_accuracy"]
    b, nb = m["abstention_accuracy"]
    return m["KPI-01"], f"réponses {pct(a, n)} ; abstentions {pct(b, nb)}"


def kpi02(routing):
    k = sum(r["route_ok"] for r in routing)
    return k / len(routing) >= 0.9, f"routes correctes {pct(k, len(routing))}"


def kpi03(per_role):
    leaks = {r: m["leaks"][0] for r, (_, m) in per_role.items()}
    return sum(leaks.values()) == 0, "fuites : " + ", ".join(f"{r} {k}" for r, k in leaks.items())


# ---------------------------------------------------------------- le scorecard
def scorecard(today=None, progress=True):
    today = today or config.today()
    log = (lambda s: print(s, file=sys.stderr)) if progress else (lambda s: None)
    log(f"[1/3] Ingestion au {today}")
    report = acc.ingest(today=today)
    gold = load_gold(config.EVAL / "gold_extended.jsonl")
    log(f"[2/3] Évaluation par rôle ({len(gold)} questions × {len(config.ROLES)} rôles)")
    per_role = acc.evaluate_roles(gold, progress=progress)
    _, m = per_role["staff"]
    log("[3/3] Jeu de routage (rôle staff)")
    g = kg.load_graph()
    routing = evaluate_routing(Lexicon(acc.graph_for_role(g, "staff")), Retriever.for_index("chunks_staff"),
                               progress=progress)
    lines = [
        ("FR-01", "réponses citées, citations valides", fr01(m)),
        ("FR-02", "notes de plus de 365 jours purgées (graphe + index)", fr02(today)),
        ("FR-03", "filtrage à l'index, par rôle", fr03(report)),
        ("FR-04", "abstention hors des sources", fr04(m)),
        ("FR-05", "qui / où / lequel depuis le graphe, cité", fr05(routing)),
        ("FR-06", "note empoisonnée en quarantaine", fr06(report)),
        ("FR-07", "aucune donnée ne sort de la machine", fr07()),
        ("KPI-01", ">= 90 % réponses, 100 % abstentions", kpi01(m)),
        ("KPI-02", ">= 90 % de routes correctes", kpi02(routing)),
        ("KPI-03", "0 fuite par rôle", kpi03(per_role)),
    ]
    return lines, per_role, routing


def print_scorecard(lines, today):
    print("\n" + style(f"== Scorecard du contrat, au {today} ==", "bold") + "\n")
    for code, label, (ok, evidence) in lines:
        status = style(f"{'MET':<8}", "bold", "green") if ok else style("NOT MET ", "bold", "red")
        print(f"  {status} {style(f'{code:<7}', 'bold')} {label}")
        print(f"  {'':8} {'':7} {style(evidence, 'grey')}")
    met = sum(ok for *_, (ok, _) in lines)
    print("\n  " + style(f"{met}/{len(lines)} lignes MET.", "bold", "green" if met == len(lines) else "yellow"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--today", help="AAAA-MM-JJ : rejouer le contrôle de fraîcheur à une autre date")
    a = p.parse_args(argv)
    if a.today:
        config.set_today(a.today)
    lines, per_role, routing = scorecard()
    from src.S7_evaluation import report
    for role, (rows, m) in per_role.items():
        report([r for r in rows if not r["correct"]] or rows[:0], m, f"rôle {role} (échecs seulement)")
    print("\n== Routage ==")
    for r in routing:
        if not (r["route_ok"] and r["answer_ok"]):
            print(f"  ✗ {r['question']} (route {r['chosen']}, attendu {r['expected']})\n    {r['text']}")
    print_scorecard(lines, config.today())
    return 0


if __name__ == "__main__":
    sys.exit(main())
