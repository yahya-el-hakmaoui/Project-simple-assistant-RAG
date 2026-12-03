"""S6 (Session 6 / TP3 partie 2) — Rendre la chaîne digne de confiance : citer, vérifier, s'abstenir.

Lancer seul :  python -m src.S6_traceability          (try_floors sur le gold étendu, puis le gold avec contrôles)
               python -m src.S6_traceability "Combien coûte un café à la cafétéria ?"

- citations_ok() : au moins une citation, et uniquement des sources réellement envoyées au LLM.
- supported()    : chaque chiffre, heure, code ou e-mail de la réponse figure dans une source citée.
- FLOOR          : sous ce score du reranker, on s'abstient SANS appeler le LLM (FR-04).
- rewrite()      : réécriture de la question (synonymes) quand le score est sous le FLOOR.
Voir docs/S6_traceability.md.
"""
import re
import sys

from src import config
from src.S4_vector_index import load_gold
from src.S5_rag_chain import as_source, build_messages, demo_retriever, generate, retrieve
from src.utils import QUIET, Trace, key, strip_accents

# Table de synonymes (TP3 E4) : clés sans accents, en minuscules.
SYNONYMS = {
    "internet": "wifi", "code": "mot de passe", "invites": "visiteurs", "bus": "navette",
    "jury": "deliberation", "paye": "salaire verse", "argent": "versees", "rate": "absences",
    "maladie": "certificat medical", "malade": "certificat medical",
}

CITE_NOTE = re.compile(r"\[\s*source\s*:\s*([^\]]+)\]", re.I)
CITE_GRAPH = re.compile(r"\[\s*graph\s*:\s*([^\]]+)\]", re.I)
CITE_BARE = re.compile(r"\[\s*([\w\-]+#\d+)\s*\]")
FACT = re.compile(r"[\w.\-]+@[\w.\-]+|\b[a-z]-\d{3}\b|\d+(?:[.,:/]\d+)*")   # e-mails et codes (aiac@2026), salles, nombres


# ---------------------------------------------------------------- 1. citations
def parse_citations(text):
    """Les identifiants cités : {"source: wifi#1", "graph: contacts.csv", …}."""
    cited = set()
    for m in CITE_NOTE.findall(text):
        if m.strip().lower().startswith("graph:"):          # « [source: graph: contacts.csv] » : bonne source, format mixte
            cited |= {f"graph: {x.strip().lower()}" for x in re.split(r"[,;]", m.split(":", 1)[1]) if x.strip()}
            continue
        cited |= {f"source: {x.strip()}" for x in re.split(r"[,;]", m) if x.strip()}
    for m in CITE_BARE.findall(text):
        cited.add(f"source: {m}")
    for m in CITE_GRAPH.findall(text):
        cited |= {f"graph: {x.strip().lower()}" for x in re.split(r"[,;]", m) if x.strip()}
    return cited


def sent_ids(sources):
    """Ce qui a été envoyé, au même format que parse_citations (un fait du graphe = un id par fichier)."""
    ids = set()
    for s in sources:
        kind, _, rest = s["cite"].partition(":")
        if kind == "graph":
            ids |= {f"graph: {f.strip().lower()}" for f in rest.split(",")}
        else:
            ids.add(s["cite"])
    return ids


def citations_ok(text, sources):
    """Citée ET réelle : au moins une citation, toutes parmi les sources envoyées."""
    cited = parse_citations(text)
    return bool(cited) and cited <= sent_ids(sources)


def cited_notes(text):
    return {c.split(": ", 1)[1].split("#")[0] for c in parse_citations(text) if c.startswith("source: ")}


# ---------------------------------------------------------------- 2. fidélité
def _norm(text):
    text = strip_accents(text.lower())
    return re.sub(r"(\d)\s*h\s*(\d\d)", r"\1:\2", text)          # 8h30 -> 8:30


def facts(text):
    """Les faits vérifiables d'une réponse : nombres, heures, notes, codes de salle, e-mails."""
    body = CITE_BARE.sub("", CITE_GRAPH.sub("", CITE_NOTE.sub("", text)))
    return {f.rstrip(".-,") for f in FACT.findall(_norm(body))}


def supported(text, sources):
    """Chaque fait de la réponse apparaît dans une source CITÉE. Attrape le chiffre inventé."""
    cited = parse_citations(text)
    pool = _norm(" ".join(s["text"] for s in sources if sent_ids([s]) & cited))
    missing = [f for f in facts(text) if f not in pool]
    return not missing, missing


def is_abstention(text):
    """La phrase d'abstention (ou son cœur) sans aucune citation."""
    return "je ne sais pas" in key(text) and not parse_citations(text)


# ---------------------------------------------------------------- 3. réécriture
def rewrite(question):
    words = []
    for w in question.split():
        k = key(w.strip("?,.!;:"))
        words.append(SYNONYMS.get(k, w))
    return " ".join(words)


# ---------------------------------------------------------------- 4. vérification (pattern « grader », style CRAG)
VERIFY_PROMPT = "Tu es un vérificateur strict. Réponds uniquement par OUI ou NON."


def verify(question, sources):
    """Un appel court au LLM : les sources répondent-elles à CETTE question, pas à une voisine ?
    Corrige la cause « correspondance faible acceptée » que le FLOOR ne sépare pas
    (« primes » contre « salaires », score 0.898). Coût : ~1 s et parfois un refus de trop (mesuré en S7)."""
    from src import llm_client as llm
    body = "\n".join(f"- {s['text']}" for s in sources)
    msgs = [{"role": "system", "content": VERIFY_PROMPT},
            {"role": "user", "content": f"Sources :\n{body}\n\nQuestion : {question}\n\n"
                                        "Les sources contiennent-elles la réponse à CETTE question précise "
                                        "(pas à une question voisine) ? Réponds OUI ou NON."}]
    verdict = llm.chat(msgs, options={"num_predict": 5})["text"].strip()
    return not key(verdict).startswith("non"), verdict


# ---------------------------------------------------------------- 5. la chaîne avec garde-fous
def answer(question, retriever, floor=None, extra_sources=(), use_rewrite=True, trace=QUIET):
    """La chaîne de S5 + FLOOR + réécriture + contrôle des citations et de la fidélité.

    extra_sources : des faits du graphe (S8). S'il y en a, le FLOOR ne filtre que les chunks des notes.
    Renvoie un dict : text, abstained, reason, score, top_notes, sources, checks…
    """
    floor = config.FLOOR if floor is None else floor
    trace.step("S6 · Recherche, puis décision du FLOOR")
    top = retrieve(question, retriever, trace)
    best = top[0][0] if top else 0.0
    rewritten = None
    if best < floor and use_rewrite:
        q2 = rewrite(question)
        if q2 != question:
            trace.show("réécriture", q2)
            top2 = retrieve(q2, retriever, trace)
            best2 = top2[0][0] if top2 else 0.0
            if best2 > best:
                top, best, rewritten = top2, best2, q2
    result = {"question": question, "rewritten": rewritten, "score": best,
              "top": [(s, c["id"]) for s, c in top], "top_notes": [c["note"] for _, c in top],
              "llm_calls": 0, "route": "notes"}

    note_sources = [as_source(c) for _, c in top] if best >= floor else []
    sources = list(extra_sources) + note_sources
    trace.show("FLOOR", f"meilleur score {best} {'>=' if best >= floor else '<'} FLOOR {floor}")
    if not sources:
        trace.show("décision", "abstention sans appeler le LLM")
        return {**result, "text": config.ABSTAIN, "abstained": True, "reason": "sous le FLOOR",
                "sources": [], "citations_ok": None, "supported": None, "missing": []}

    if config.VERIFY and note_sources and not extra_sources:
        trace.step("S6 · Vérification : les sources répondent-elles à CETTE question ?")
        ok_topic, verdict = verify(question, note_sources)
        result["llm_calls"] += 1
        trace.show("vérificateur", verdict)
        if not ok_topic:
            return {**result, "text": config.ABSTAIN, "abstained": True, "reason": "vérification : sujet voisin",
                    "sources": [s["cite"] for s in sources], "citations_ok": None, "supported": None, "missing": []}

    out = generate_checked(question, sources, trace)
    out["llm_calls"] += result["llm_calls"]
    return {**result, **out}


def generate_checked(question, sources, trace=QUIET):
    """Générer, contrôler (citée, réelle, fidèle), une seule nouvelle tentative bornée, sinon abstention.
    Partagé par la route notes (ici) et la route graphe (S8)."""
    messages = build_messages(question, sources)
    trace.step("S6 · Prompt envoyé au LLM")
    trace.show("utilisateur", "\n" + messages[1]["content"])
    trace.step(f"S6 · Génération ({config.LLM_MODEL})")
    out = generate(messages, trace)
    calls, text = 1, out["text"]

    def problems(t):
        if is_abstention(t):
            return None
        if not citations_ok(t, sources):
            return f"tes citations {sorted(parse_citations(t)) or '(aucune)'} ne correspondent pas aux sources"
        sup, missing = supported(t, sources)
        return None if sup else f"les faits {missing} ne figurent pas dans les sources que tu cites"

    issue = problems(text)
    if issue:
        trace.show("contrôle", f"{issue} -> nouvelle tentative")
        retry = messages + [{"role": "assistant", "content": text},
                            {"role": "user", "content": f"Problème : {issue}. Réécris ta réponse en citant, après "
                             "chaque phrase, l'identifiant exact de la source qui contient ce fait, par exemple "
                             f"[{sources[0]['cite']}]."}]
        out = generate(retry, trace)
        calls, text = 2, out["text"]

    trace.step("S6 · Contrôles")
    cites = [s["cite"] for s in sources]
    base = {"sources": cites, "llm_calls": calls, "stats": out["stats"]}
    if is_abstention(text):
        trace.show("décision", "le LLM s'abstient")
        return {**base, "text": config.ABSTAIN, "abstained": True, "reason": "abstention du LLM",
                "citations_ok": None, "supported": None, "missing": []}
    ok = citations_ok(text, sources)
    sup, missing = supported(text, sources)
    trace.show("citées", sorted(parse_citations(text)))
    trace.show("citations valides", ok)
    trace.show("fidélité (faits)", "ok" if sup else f"faits absents des sources citées : {missing}")
    if not ok or not sup:
        trace.show("décision", "abstention : réponse non traçable")
        return {**base, "text": config.ABSTAIN, "abstained": True,
                "reason": "citations invalides" if not ok else "réponse non fidèle", "draft": text,
                "citations_ok": ok, "supported": sup, "missing": missing}
    return {**base, "text": text, "abstained": False, "reason": None,
            "citations_ok": ok, "supported": sup, "missing": missing}


# ---------------------------------------------------------------- 6. choisir le FLOOR par la mesure
def try_floors(gold, retriever, floors=None):
    """Sans LLM : seuls le score du reranker et la note retrouvée décident.
    Une question à répondre est « correcte » si score >= FLOOR et la bonne note est dans le top 3 ;
    une question à refuser l'est si score < FLOOR."""
    floors = floors or [round(x * 0.05, 2) for x in range(0, 20)]
    rows = []
    for g in gold:
        top = retrieve(g["question"], retriever)
        q2 = rewrite(g["question"])
        if q2 != g["question"]:
            top2 = retrieve(q2, retriever)
            if top2 and (not top or top2[0][0] > top[0][0]):
                top = top2
        best = top[0][0] if top else 0.0
        rows.append({"q": g["question"], "expected": g.get("answer_note"), "best": best,
                     "found": g.get("answer_note") in [c["note"] for _, c in top]})
    table = []
    for f in floors:
        ans = sum(r["best"] >= f and r["found"] for r in rows if r["expected"])
        ref = sum(r["best"] < f for r in rows if not r["expected"])
        table.append((f, ans, ref))
    highest_refuse = max((r["best"] for r in rows if not r["expected"]), default=0)
    lowest_answer = min((r["best"] for r in rows if r["expected"] and r["found"]), default=1)
    return {"rows": rows, "table": table, "band": (highest_refuse, lowest_answer),
            "n_answer": sum(1 for r in rows if r["expected"]), "n_refuse": sum(1 for r in rows if not r["expected"])}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    retriever = demo_retriever()
    if argv:
        r = answer(" ".join(argv), retriever, trace=Trace(True))
        print("\nRéponse :", r["text"])
        return 0
    res = try_floors(load_gold(config.EVAL / "gold_extended.jsonl"), retriever)
    print(f"try_floors sur le gold étendu ({res['n_answer']} à répondre, {res['n_refuse']} à refuser) :\n")
    print("| FLOOR | Réponses possibles | Abstentions correctes |\n|---|---|---|")
    for f, a, r in res["table"]:
        print(f"| {f:.2f} | {a}/{res['n_answer']} | {r}/{res['n_refuse']} |")
    lo, hi = res["band"]
    print(f"\nBande de fonctionnement : ] {lo} ; {hi} ]  (plus haute question à refuser ; plus basse à répondre)")
    print("\nScores par question :")
    for r in sorted(res["rows"], key=lambda r: r["best"]):
        tag = "REFUSER" if not r["expected"] else ("ok" if r["found"] else "NOTE ABSENTE")
        print(f"  {r['best']:.3f}  {tag:<12} {r['q']}")
    print(f"\nLe gold set avec FLOOR = {config.FLOOR} et les contrôles :")
    for g in load_gold(config.EVAL / "gold.jsonl"):
        r = answer(g["question"], retriever)
        flag = "ABST" if r["abstained"] else f"cit={r['citations_ok']} fid={r['supported']}"
        print(f"\nQ: {g['question']}  (attendu : {g['answer_note']}) [{flag}, score {r['score']}]")
        print(f"A: {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
