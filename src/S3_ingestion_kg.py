"""S3 (Session 3 / TP1) — Pipeline d'ingestion -> graphe de connaissances (KG).

Lancer seul :  python -m src.S3_ingestion_kg        (rapport qualité + questions de compétence)

Cinq étapes, une petite fonction chacune :
    collect -> extract -> normalize -> enrich -> load
Le graphe répond aux questions de relation (« qui contacter pour les bourses, et où ? ») que la
recherche par similarité ne sait pas traiter. Voir docs/S3_ontology.md.
"""
import csv
import json
import sys

import networkx as nx

from src import config
from src.utils import QUIET, Trace, age_days, key, load_notes

# ---------------------------------------------------------------- ontologie
# Dérivée des questions de compétence (docs/S3_ontology.md). Rien n'y entre sans une question qui l'exige.
ONTOLOGY = {
    "ABOUT":       ("note",    "topic"),
    "OWNED_BY":    ("topic",   "service"),
    "MEMBER_OF":   ("person",  "service"),
    "OFFICE_IN":   ("person",  "room"),
    "LOCATED_IN":  ("room",    "building"),
    "TEACHES":     ("person",  "module"),
    "PART_OF":     ("module",  "filiere"),
    "REQUIRES":    ("module",  "module"),
    "COORDINATES": ("person",  "filiere"),
    "HOSTED_BY":   ("filiere", "service"),
}

CSV_FILES = ["topics.csv", "contacts.csv", "salles.csv", "filieres.csv", "modules.csv"]
REQUIRED = {                       # colonnes sans lesquelles une ligne est rejetée
    "topics.csv": ["topic", "service"],
    "contacts.csv": ["person", "service", "bureau"],
    "salles.csv": ["bureau", "batiment"],
    "filieres.csv": ["filiere", "departement"],
    "modules.csv": ["module", "filiere", "enseignant"],
}


# ---------------------------------------------------------------- 1. collect
def collect(extra_notes=()):
    """Les sources du périmètre d'ingestion (S2). extra_notes = notes de l'inbox acceptées par la porte (S9)."""
    return {
        "notes": load_notes(config.RAW) + list(extra_notes),
        "csv": {name: config.STRUCTURED / name for name in CSV_FILES},
    }


# ---------------------------------------------------------------- 2. extract
def extract(sources):
    """Chaque source devient une liste d'enregistrements simples, quel que soit son format."""
    records = {"notes": sources["notes"]}
    for name, path in sources["csv"].items():
        with open(path, newline="", encoding="utf-8") as f:
            records[name] = list(csv.DictReader(f))
    return records


# ---------------------------------------------------------------- 3. normalize
def normalize(records, report):
    """Valeurs nettoyées (espaces), lignes incomplètes rejetées, doublons fusionnés.
    Les jointures se font ensuite sur key() : casse et accents ne cassent plus rien."""
    out = {"notes": records["notes"]}
    for name in CSV_FILES:
        rows, seen = [], {}
        for i, row in enumerate(records[name], start=2):          # ligne 1 = en-tête
            row = {k.strip(): (v or "").strip() for k, v in row.items()}
            missing = [c for c in REQUIRED[name] if not row.get(c)]
            if missing:
                report["rejected"].append(f"{name}:{i} colonne(s) vide(s) {missing}")
                continue
            ident = key(row[REQUIRED[name][0]])
            if ident in seen:
                report["duplicates"].append(f"{name}:{i} '{row[REQUIRED[name][0]]}' = ligne {seen[ident]}")
                continue
            seen[ident] = i
            rows.append(row)
        out[name] = rows
    return out


# ---------------------------------------------------------------- 4. enrich
def enrich(records, report, today):
    """Ce qu'aucune source ne dit : l'âge de chaque note (FR-02) et son service propriétaire."""
    owner = {key(r["topic"]): r["service"] for r in records["topics.csv"]}
    kept = []
    for note in records["notes"]:
        note["age_days"] = age_days(note["updated"], today)
        note["owner"] = owner.get(note["topic"])
        if note["age_days"] is not None and note["age_days"] > config.MAX_AGE_DAYS:
            report["purged"].append(f"{note['id']} (updated {note['updated']}, {note['age_days']} jours)")
            continue                                           # FR-02 : ni nœud, ni chunk
        kept.append(note)
    records["notes"] = kept
    return records


# ---------------------------------------------------------------- 5. load
def nid(kind, name):
    return f"{kind}:{key(name)}"


def add_node(g, kind, name, **props):
    """Trouver ou créer (comme MERGE) : relancer l'ingestion ne duplique rien.
    Le nom affiché garde la variante accentuée (« Scolarité » plutôt que « Scolarite »)."""
    n = nid(kind, name)
    if n not in g:
        g.add_node(n, kind=kind, name=name, **props)
    else:
        if _accents(name) > _accents(g.nodes[n]["name"]):
            g.nodes[n]["name"] = name
        for k, v in props.items():
            g.nodes[n].setdefault(k, v)
    return n


def _accents(s):
    return sum(ord(c) > 127 for c in s)


def add_edge(g, src, rel, dst, source):
    """Chaque arête est vérifiée contre l'ontologie : une erreur au chargement, pas au moment de la question."""
    expected = ONTOLOGY[rel]
    got = (g.nodes[src]["kind"], g.nodes[dst]["kind"])
    if got != expected:
        raise ValueError(f"{rel} attend {expected}, reçu {got} ({src} -> {dst})")
    g.add_edge(src, dst, key=rel, rel=rel, source=source)      # même clé = même arête : idempotent


def load(records, g=None):
    g = g if g is not None else nx.MultiDiGraph()
    for r in records["topics.csv"]:
        add_edge(g, add_node(g, "topic", r["topic"]), "OWNED_BY", add_node(g, "service", r["service"]), "topics.csv")
    for r in records["salles.csv"]:
        room = add_node(g, "room", r["bureau"], etage=r.get("etage", ""))
        add_edge(g, room, "LOCATED_IN", add_node(g, "building", r["batiment"]), "salles.csv")
    for r in records["contacts.csv"]:
        p = add_node(g, "person", r["person"], fonction=r.get("fonction", ""), email=r.get("email", ""))
        add_edge(g, p, "MEMBER_OF", add_node(g, "service", r["service"]), "contacts.csv")
        add_edge(g, p, "OFFICE_IN", add_node(g, "room", r["bureau"]), "contacts.csv")
    for r in records["filieres.csv"]:
        f = add_node(g, "filiere", r["filiere"])
        add_edge(g, f, "HOSTED_BY", add_node(g, "service", r["departement"]), "filieres.csv")
        if r.get("coordinateur"):
            add_edge(g, add_node(g, "person", r["coordinateur"]), "COORDINATES", f, "filieres.csv")
    for r in records["modules.csv"]:
        m = add_node(g, "module", r["module"], semestre=r.get("semestre", ""))
        add_edge(g, m, "PART_OF", add_node(g, "filiere", r["filiere"]), "modules.csv")
        add_edge(g, add_node(g, "person", r["enseignant"]), "TEACHES", m, "modules.csv")
        for pre in filter(None, (x.strip() for x in r.get("prerequis", "").split(";"))):
            add_edge(g, m, "REQUIRES", add_node(g, "module", pre), "modules.csv")
    for n in records["notes"]:
        note = add_node(g, "note", n["id"], role=n["role"], updated=n["updated"] or "", origin=n["origin"])
        add_edge(g, note, "ABOUT", add_node(g, "topic", n["topic"]), f"{n['id']}.md")
    return g


# ---------------------------------------------------------------- le pipeline complet
def ingest(extra_notes=(), today=None, trace=QUIET):
    """Les cinq étapes, puis le rapport qualité. Renvoie (graphe, notes gardées, rapport)."""
    today = today or config.today()
    report = {"today": today.isoformat(), "rejected": [], "duplicates": [], "purged": []}
    trace.step("S3 · Ingestion : collect -> extract -> normalize -> enrich -> load")
    sources = collect(extra_notes)
    trace.show("collect", f"{len(sources['notes'])} notes + {len(sources['csv'])} CSV")
    records = extract(sources)
    trace.show("extract", ", ".join(f"{k}: {len(v)}" for k, v in records.items()))
    records = normalize(records, report)
    records = enrich(records, report, today)
    g = load(records)
    report.update(quality(g))
    report["notes_kept"] = [n["id"] for n in records["notes"]]
    for k in ("rejected", "duplicates", "purged", "orphans"):
        trace.show(k, report[k] or "aucun")
    trace.show("graphe", f"{report['nodes']} nœuds, {report['edges']} arêtes")
    return g, records["notes"], report


def quality(g):
    """Les comptes qui permettent de repérer une jointure ratée (sans eux : aucune erreur visible)."""
    kinds, rels = {}, {}
    for _, d in g.nodes(data=True):
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    for *_, d in g.edges(data=True):
        rels[d["rel"]] = rels.get(d["rel"], 0) + 1
    orphans = [d["name"] for n, d in g.nodes(data=True)
               if d["kind"] == "topic" and not out(g, n, "OWNED_BY")]
    orphans += [d["name"] for n, d in g.nodes(data=True)
                if d["kind"] == "person" and not out(g, n, "MEMBER_OF")]
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "by_kind": kinds, "by_rel": rels, "orphans": orphans}


# ---------------------------------------------------------------- persistance
def save_graph(g, path=None):
    path = path or config.STORAGE / config.KG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nx.node_link_data(g, edges="edges"), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_graph(path=None):
    path = path or config.STORAGE / config.KG_FILE
    if not path.exists():
        raise FileNotFoundError(f"Graphe absent ({path}). Lancer d'abord : python main.py --ingest")
    return nx.node_link_graph(json.loads(path.read_text(encoding="utf-8")), multigraph=True, edges="edges")


# ---------------------------------------------------------------- requêtes (parcours)
def out(g, node, rel):
    """Suivre les arêtes rel vers l'avant."""
    return [v for _, v, k in g.out_edges(node, keys=True) if k == rel] if node in g else []


def into(g, node, rel):
    """Suivre les arêtes rel vers l'arrière."""
    return [u for u, _, k in g.in_edges(node, keys=True) if k == rel] if node in g else []


def find(g, kind, name):
    n = nid(kind, name)
    return n if n in g else None


def names(g, nodes):
    return [g.nodes[n]["name"] for n in nodes]


def person_info(g, p):
    """Une personne et tout ce qui la situe : fonction, service, e-mail, bureau, bâtiment, étage."""
    d = g.nodes[p]
    room = next(iter(out(g, p, "OFFICE_IN")), None)
    building = next(iter(out(g, room, "LOCATED_IN")), None) if room else None
    return {
        "person": d["name"], "fonction": d.get("fonction", ""), "email": d.get("email", ""),
        "service": ", ".join(names(g, out(g, p, "MEMBER_OF"))),
        "bureau": g.nodes[room]["name"] if room else None,
        "etage": g.nodes[room].get("etage") if room else None,
        "batiment": g.nodes[building]["name"] if building else None,
    }


def contact_for(g, topic):
    """CQ1 : sujet -> service -> personnes. [] = je ne sais pas."""
    t = find(g, "topic", topic)
    return [person_info(g, p) for s in out(g, t, "OWNED_BY") for p in into(g, s, "MEMBER_OF")]


def members_of(g, service):
    s = find(g, "service", service)
    return [person_info(g, p) for p in into(g, s, "MEMBER_OF")]


def office_of(g, person):
    """CQ2 : personne -> bureau -> bâtiment."""
    p = find(g, "person", person)
    return person_info(g, p) if p else None


def notes_about(g, topic):
    """CQ3 : quelle note explique ce sujet ?"""
    return names(g, into(g, find(g, "topic", topic), "ABOUT"))


def teacher_of(g, module):
    """CQ4 : qui enseigne ce module ?"""
    return [person_info(g, p) for p in into(g, find(g, "module", module), "TEACHES")]


def prerequisites(g, module, transitive=False):
    """CQ5 : les modules à valider avant celui-ci (directs, ou toute la chaîne)."""
    m = find(g, "module", module)
    if not transitive:
        return names(g, out(g, m, "REQUIRES"))
    seen, todo = [], list(out(g, m, "REQUIRES"))
    while todo:
        x = todo.pop(0)
        if x not in seen:
            seen.append(x)
            todo += out(g, x, "REQUIRES")
    return names(g, seen)


def coordinator_of(g, filiere):
    """CQ6 : qui coordonne cette filière ?"""
    return [person_info(g, p) for p in into(g, find(g, "filiere", filiere), "COORDINATES")]


def modules_of(g, filiere):
    """CQ7 : les modules d'une filière, avec leur semestre."""
    return sorted(((g.nodes[m].get("semestre", ""), g.nodes[m]["name"])
                   for m in into(g, find(g, "filiere", filiere), "PART_OF")))


def department_of(g, filiere):
    """CQ8 : le département qui porte la filière."""
    return names(g, out(g, find(g, "filiere", filiere), "HOSTED_BY"))


def modules_taught(g, person):
    """CQ9 : CQ4 parcourue à l'envers."""
    return names(g, out(g, find(g, "person", person), "TEACHES"))


def topics_of(g, person):
    """CQ10 : CQ1 parcourue à l'envers."""
    p = find(g, "person", person)
    return names(g, [t for s in out(g, p, "MEMBER_OF") for t in into(g, s, "OWNED_BY")])


# ---------------------------------------------------------------- démonstration
def main():
    g, notes, report = ingest(trace=Trace(True))
    print("\nPar type :", report["by_kind"])
    print("Par relation :", report["by_rel"])
    print("\nQuestions de compétence :")
    print("CQ1  Qui contacter pour les bourses ?      ", contact_for(g, "bourses"))
    print("CQ1  Qui contacter pour le parking ?       ", contact_for(g, "parking") or "Je ne sais pas.")
    print("CQ2  Où est le bureau de Karim Tazi ?      ", office_of(g, "Karim Tazi"))
    print("CQ3  Quelle note explique les examens ?    ", notes_about(g, "examens"))
    print("CQ4  Qui enseigne Aérodynamique ?          ", [p["person"] for p in teacher_of(g, "Aérodynamique")])
    print("CQ5  Prérequis de Systèmes embarqués ?     ", prerequisites(g, "Systèmes embarqués"))
    print("CQ5+ Chaîne avant Gestion des connaissances", prerequisites(g, "Gestion des connaissances", True))
    print("CQ6  Qui coordonne Génie Électrique ?      ", [p["person"] for p in coordinator_of(g, "Genie electrique")])
    print("CQ7  Modules de Génie Informatique ?       ", modules_of(g, "Génie Informatique"))
    print("CQ8  Département de Génie Aéronautique ?   ", department_of(g, "Génie Aéronautique"))
    print("CQ9  Modules de Leila Benjelloun ?         ", modules_taught(g, "Leila Benjelloun"))
    print("CQ10 Sujets du service de Youssef Alami ?  ", topics_of(g, "Youssef Alami"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
