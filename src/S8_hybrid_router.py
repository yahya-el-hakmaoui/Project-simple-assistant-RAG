"""S8 (Session 8 / TP5) — Sources hybrides : router chaque question vers les notes, le graphe, ou les deux.

Lancer seul :  python -m src.S8_hybrid_router                 (routing.jsonl : routes hors ligne, puis réponses)
               python -m src.S8_hybrid_router "Qui enseigne Aérodynamique et où est son bureau ?"

    notes (VDB)  -> S6 : comment, quand, combien, que faire
    graphe (KG)  -> S3 : qui, où, lequel, avant quoi
    les deux     -> question composée : faits du graphe + chunks des notes dans le même prompt
Le LLM rédige TOUJOURS la réponse ; le routeur (des règles) décide seulement où chercher.
Repli : graphe sans résultat -> notes -> sous le FLOOR -> abstention.
Voir docs/S8_hybrid_routing.md.
"""
import json
import re
import sys

from src import config
from src import S3_ingestion_kg as kg
from src.S6_traceability import answer as notes_answer
from src.S6_traceability import cited_notes, generate_checked
from src.utils import QUIET, Trace, key, stem

ALIASES = {"bourse": "bourses", "pfe": "stages", "stage": "stages", "bus": "transport", "navette": "transport",
           "jury": "deliberations", "deliberation": "deliberations", "salaire": "paie", "salaires": "paie",
           "internet": "wifi", "ticket": "support", "helpdesk": "support", "examen": "examens",
           "absence": "absences", "labo": "laboratoires", "laboratoire": "laboratoires", "club": "clubs",
           "cantine": "restauration", "repas": "restauration", "livre": "bibliotheque", "inscrire": "inscription"}
TEXT_WORDS = {"comment", "quand", "combien", "pourquoi", "procedure"}
CONTACT_WORDS = {"contacter", "contact", "joindre", "adresser", "responsable", "responsables"}
LOCATION_WORDS = {"bureau", "batiment", "etage", "salle"}
TEACH_WORDS = {"enseigne", "enseignent", "enseignant", "enseignante", "prof", "professeur", "professeure"}
PREREQ_WORDS = {"prerequis", "avant"}
COORD_WORDS = {"coordonne", "coordinateur", "coordinatrice", "coordination"}


# ---------------------------------------------------------------- 1. lire la question
class Lexicon:
    """Les entités connues du graphe, indexées par leur clé (sans accents ni casse)."""

    def __init__(self, g):
        self.g = g
        self.by_kind = {}
        for n, d in g.nodes(data=True):
            self.by_kind.setdefault(d["kind"], {})[key(d["name"])] = d["name"]
        # un nom de famille seul suffit s'il est unique (« Kettani »)
        self.last_names = {}
        for k, name in self.by_kind.get("person", {}).items():
            self.last_names.setdefault(k.split()[-1], []).append(name)

    def find(self, kind, qkey):
        return [name for k, name in self.by_kind.get(kind, {}).items() if re.search(rf"\b{re.escape(k)}\b", qkey)]


def signals(question, lex):
    raw = question.lower()
    qkey = key(question)
    words = set(re.findall(r"[a-z0-9]+", qkey))
    stems = {stem(w) for w in words}
    persons = lex.find("person", qkey) or [n for w in words for n in lex.last_names.get(w, []) if len(lex.last_names[w]) == 1]
    topics_known = lex.by_kind.get("topic", {})
    topics = sorted({k for k in topics_known if stem(k) in stems}
                    | {ALIASES[w] for w in words if w in ALIASES and ALIASES[w] in topics_known})
    return {
        "words": words,
        "persons": sorted(set(persons)),
        "modules": lex.find("module", qkey),
        "filieres": lex.find("filiere", qkey),
        "services": lex.find("service", qkey),
        "topics": topics,
        "text": bool(words & TEXT_WORDS) or "que faire" in qkey,
        "who": "qui" in words,
        "contact": bool(words & CONTACT_WORDS),
        "where": "où" in raw or bool(words & LOCATION_WORDS),
        "teach": bool(words & TEACH_WORDS),
        "prereq": bool(words & PREREQ_WORDS) or "faut-il valider" in qkey,
        "coord": bool(words & COORD_WORDS),
        "modules_word": bool(words & {"module", "modules"}),
    }


# ---------------------------------------------------------------- 2. interroger le graphe
def _person_fact(p, lead=""):
    """Le nom et le code du bureau en premier : un petit modèle recopie mieux ce qui est en tête."""
    where = (f"Bureau {p['bureau']} (bâtiment {p['batiment']}, étage {p['etage']})" if p["bureau"]
             else "Bureau inconnu")
    return f"{lead}{p['person']}, {p['fonction']} ({p['service']}). {where}. E-mail : {p['email']}."


def graph_facts(sig, g):
    """Les requêtes de S3 que les signaux demandent. Chaque fait dit de quels fichiers il vient (FR-01)."""
    facts = []
    def add(files, text):
        if text and not any(f["text"] == text for f in facts):
            facts.append({"cite": f"source: graph#{len(facts) + 1}", "files": list(files), "text": text})

    for name in sig["persons"]:
        add(["contacts.csv", "salles.csv"], _person_fact(kg.office_of(g, name)))
        if sig["teach"] or sig["modules_word"]:
            mods = kg.modules_taught(g, name)
            add(["modules.csv"], f"{name} enseigne : {', '.join(mods)}." if mods else f"{name} n'enseigne aucun module.")
    for m in sig["modules"]:
        if sig["prereq"]:
            pre = kg.prerequisites(g, m)
            add(["modules.csv"], f"Prérequis de {m} : {', '.join(pre)}." if pre else f"{m} n'a aucun prérequis.")
        if sig["who"] or sig["teach"] or sig["where"] or not sig["prereq"]:
            for p in kg.teacher_of(g, m):
                add(["modules.csv", "contacts.csv", "salles.csv"], _person_fact(p, f"{m} est enseigné par "))
    for f in sig["filieres"]:
        if sig["coord"] or sig["who"] or not sig["modules_word"]:
            for p in kg.coordinator_of(g, f):
                add(["filieres.csv", "contacts.csv", "salles.csv"], _person_fact(p, f"La filière {f} est coordonnée par "))
            dep = kg.department_of(g, f)
            add(["filieres.csv"], f"La filière {f} est portée par le {', '.join(dep)}." if dep else "")
        if sig["modules_word"]:
            mods = kg.modules_of(g, f)
            add(["modules.csv"], f"Modules de {f} : " + ", ".join(f"{n} ({s})" for s, n in mods) + ".")
    if not facts and sig["topics"] and (sig["who"] or sig["contact"] or sig["where"]):
        for t in sig["topics"]:
            for p in kg.contact_for(g, t):
                add(["topics.csv", "contacts.csv", "salles.csv"],
                    _person_fact(p, f"Le sujet « {g.nodes[kg.nid('topic', t)]['name']} » est géré par le service "
                                    f"{p['service']}. Contact : "))
    if not facts and sig["services"] and (sig["who"] or sig["contact"] or sig["where"]):
        for s in sig["services"]:
            for p in kg.members_of(g, s):
                add(["contacts.csv", "salles.csv"], _person_fact(p))
    return facts


def render_graph_citations(text, facts):
    """Le LLM cite [source: graph#1] (un seul format, plus simple pour un petit modèle) ;
    l'utilisateur voit les fichiers réellement utilisés : [graph: topics.csv, contacts.csv]."""
    files = {f["cite"].split(": ", 1)[1]: f["files"] for f in facts}

    def repl(m):
        items = [x.strip() for x in re.split(r"[,;]", m.group(1)) if x.strip()]
        graph = [x for x in items if x in files]
        if not graph:
            return m.group(0)
        used = sorted({fl for x in graph for fl in files[x]}, key=lambda fl: ["topics.csv", "contacts.csv",
                      "salles.csv", "filieres.csv", "modules.csv"].index(fl))
        notes = [x for x in items if x not in files]
        out = f"[graph: {', '.join(used)}]"
        return out + (f" [source: {', '.join(notes)}]" if notes else "")

    return re.sub(r"\[\s*(?:source\s*:\s*)?([^\]]*graph#\d+[^\]]*)\]", repl, text)


# ---------------------------------------------------------------- 3. router
def route(question, lex):
    """Renvoie (route, signaux, faits). En cas de doute : les notes (elles ont un FLOOR, le graphe non)."""
    sig = signals(question, lex)
    facts = graph_facts(sig, lex.g)
    if not facts:
        return "notes", sig, facts
    # « qui préside le jury ? » : le graphe donne la personne, la note donne son rôle -> les deux.
    implicit_role = sig["who"] and sig["topics"] and not sig["contact"] and not (sig["persons"] or sig["modules"] or sig["filieres"])
    return ("both" if sig["text"] or implicit_role else "graph"), sig, facts


# ---------------------------------------------------------------- 4. répondre
def answer_from_facts(question, facts, trace=QUIET):
    """Route graphe : le LLM rédige à partir des faits seuls, avec les mêmes contrôles que S6."""
    return generate_checked(question, facts, trace)


def answer(question, retriever, lex, trace=QUIET):
    """Router, interroger, répondre. Chaque chemin finit par une citation ou une abstention."""
    r, sig, facts = route(question, lex)
    trace.step("S8 · Routage")
    shown = {k: v for k, v in sig.items() if k != "words" and v}
    trace.show("signaux", shown or "aucun")
    trace.show("route", r)
    trace.items("faits du graphe", [f"[{f['cite']}] {f['text']}  ({', '.join(f['files'])})" for f in facts] or ["aucun"])
    if r == "graph":
        res = answer_from_facts(question, facts, trace)
        res.update({"question": question, "route": "graph", "score": None, "top_notes": []})
    else:
        res = notes_answer(question, retriever, extra_sources=facts if r == "both" else (), trace=trace)
        res["route"] = r
    res["text"] = render_graph_citations(res["text"], facts)
    files = {f["cite"]: "graph: " + ", ".join(f["files"]) for f in facts}
    res["sources"] = list(dict.fromkeys(files.get(c, c) for c in res.get("sources", [])))
    return res


# ---------------------------------------------------------------- 5. le jeu de test du routage
def load_routing(path=None):
    with open(path or config.EVAL / "routing.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def route_ok(expected, chosen):
    """Une question à refuser ne doit jamais partir vers le graphe : il n'a pas de FLOOR."""
    return chosen == "notes" if expected == "abstain" else chosen == expected


def answer_ok(row, res, note_ids):
    if row["route"] == "abstain":
        return res["abstained"]
    if res["abstained"]:
        return False
    text = key(res["text"])
    for part in (p.strip() for p in re.split(r"[+,;]", row["expected"])):
        if part in note_ids:
            if part not in cited_notes(res["text"]):
                return False
        elif key(part) not in text:
            return False
    return True


def evaluate_routing(lex, retriever=None, rows=None, progress=False):
    """Hors ligne (sans LLM) : la route. Avec un retriever : la route ET la réponse."""
    rows = rows or load_routing()
    note_ids = {n.split(":", 1)[1] for n, d in lex.g.nodes(data=True) if d["kind"] == "note"}
    out = []
    for i, row in enumerate(rows, 1):
        chosen, _, _ = route(row["question"], lex)
        v = {"question": row["question"], "expected": row["route"], "chosen": chosen,
             "route_ok": route_ok(row["route"], chosen)}
        if retriever is not None:
            res = answer(row["question"], retriever, lex)
            v["answer_ok"], v["text"] = answer_ok(row, res, note_ids), res["text"]
        out.append(v)
        if progress:
            print(f"  [{i:>2}/{len(rows)}] {row['question']}", file=sys.stderr)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    from src.S5_rag_chain import demo_retriever
    g, _, _ = kg.ingest()
    lex = Lexicon(g)
    retriever = demo_retriever()
    if argv:
        res = answer(" ".join(argv), retriever, lex, Trace(True))
        print("\nRéponse :", res["text"])
        return 0
    rows = evaluate_routing(lex, retriever, progress=True)
    print("\n| Route attendue | Route choisie | Réponse | Question |\n|---|---|---|---|")
    for v in rows:
        print(f"| {v['expected']} | {v['chosen']} {'✓' if v['route_ok'] else '✗'} | "
              f"{'✓' if v['answer_ok'] else '✗'} | {v['question']} |")
    n = len(rows)
    print(f"\nRoutes correctes : {sum(v['route_ok'] for v in rows)}/{n} (KPI-02 : >= 90 %)")
    print(f"Réponses correctes : {sum(v['answer_ok'] for v in rows)}/{n}")
    for v in rows:
        if not v["answer_ok"]:
            print(f"\n  ✗ {v['question']}\n    {v['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
