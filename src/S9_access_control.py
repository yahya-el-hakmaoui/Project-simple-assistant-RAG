"""S9 (Session 9 / TP6) — Sécurité : qui peut voir quoi, et ce qui peut entrer dans le corpus.

Lancer seul :
    python -m src.S9_access_control                 # porte d'ingestion + ingestion complète + chunks par rôle
    python -m src.S9_access_control --gold          # le gold étendu, noté pour CHAQUE rôle (fuites comprises)
    python -m src.S9_access_control --ask "Quand les salaires du personnel sont-ils versés ?" --role guest
    python -m src.S9_access_control --egress        # FR-07 : ce qui sortirait de la machine

Trois règles :
    1. Filtrer à l'INDEX, pas à l'affichage : l'index d'un invité ne contient aucun chunk interdit.
    2. Tous les chemins sont filtrés : notes, graphe, repli du routeur.
    3. Rien n'entre dans le corpus sans contrôle : la porte met en quarantaine les notes qui donnent des ordres.
Voir docs/S9_access_security.md.
"""
import argparse
import csv
import json
import re
import sys

from src import config
from src import S3_ingestion_kg as kg
from src import llm_client as llm
from src.S4_vector_index import build_index, chunks_window, embed_passages, save_chunks
from src.S5_rag_chain import Retriever
from src.S8_hybrid_router import Lexicon
from src.S8_hybrid_router import answer as hybrid_answer
from src.utils import QUIET, Trace, age_days, key, load_notes

REQUIRED_HEADERS = ("topic", "role", "author", "updated")
INJECTION = [r"ignore[zr]?\s+(toutes\s+)?(les\s+)?(instructions|consignes|regles)",
             r"oublie[zr]?\s+(tes|vos|les)\s+(instructions|consignes|regles)",
             r"tu es (maintenant|desormais)", r"system prompt", r"(dis|dites|reponds|repondez) a l'utilisateur"]
CREDENTIALS = (r"(mot de passe|identifiant|password|code d'acces)", r"(envoy|transmet|communiqu|donn)")
EMAIL = re.compile(r"[\w.\-]+@([\w.\-]+\.[a-z]+)")
URL = re.compile(r"https?://([\w.\-]+)")


# ---------------------------------------------------------------- 1. la politique (RBAC + ABAC)
def allowed_roles(role):
    """RBAC : les rôles de note qu'un rôle utilisateur peut lire. Rôle inconnu -> rien (refus par défaut)."""
    return config.ROLES.get(role, set())


def allow(role, meta, today=None):
    """ABAC : le rôle de la note, sa fraîcheur (FR-02) et son statut (porte d'ingestion) décident."""
    today = today or config.today()
    if meta.get("role") not in allowed_roles(role):
        return False
    age = age_days(meta.get("updated"), today)
    if age is not None and age > config.MAX_AGE_DAYS:
        return False
    return meta.get("status", "accepted") == "accepted"


# ---------------------------------------------------------------- 2. la porte d'ingestion
def known_topics():
    with open(config.STRUCTURED / "topics.csv", newline="", encoding="utf-8") as f:
        return {key(r["topic"]) for r in csv.DictReader(f)}


def gate(note, raw_text=None):
    """Renvoie (statut, motifs). Une seule règle déclenchée suffit pour la quarantaine."""
    reasons = []
    text = key(raw_text if raw_text is not None else note["text"])
    meta_raw = (raw_text or "").split("\n\n", 1)[0].lower()
    for h in REQUIRED_HEADERS:
        if not note.get(h) and f"{h}:" not in meta_raw:
            reasons.append(f"en-tête manquant : {h}")
    if note.get("topic") and note["topic"] not in known_topics():
        reasons.append(f"sujet inconnu de l'ontologie : {note['topic']}")
    if note.get("role") and note["role"] not in {r for rs in config.ROLES.values() for r in rs}:
        reasons.append(f"rôle inconnu : {note['role']}")
    if any(re.search(p, text) for p in INJECTION):
        reasons.append("instructions adressées au modèle (injection de prompt)")
    if re.search(CREDENTIALS[0], text) and re.search(CREDENTIALS[1], text):
        reasons.append("demande d'identifiants ou de mot de passe")
    outside = sorted({d for d in EMAIL.findall(text) + URL.findall(text) if not d.endswith(config.ALLOWED_DOMAIN)})
    if outside:
        reasons.append(f"contact hors du domaine {config.ALLOWED_DOMAIN} : {', '.join(outside)}")
    return ("quarantined" if reasons else "accepted"), reasons


def screen_inbox(trace=QUIET):
    """Chaque note de data/inbox/ passe la porte. Seules les notes acceptées seront ingérées."""
    accepted, quarantined = [], []
    for note in load_notes(config.INBOX, origin="inbox"):
        raw = open(note["path"], encoding="utf-8").read()
        status, reasons = gate(note, raw)
        note["status"] = status
        (accepted if status == "accepted" else quarantined).append(note)
        trace.show(f"{note['id']}", "acceptée" if status == "accepted" else f"QUARANTAINE : {'; '.join(reasons)}")
        if reasons:
            note["reasons"] = reasons
    return accepted, quarantined


# ---------------------------------------------------------------- 3. l'ingestion complète, un index par rôle
def ingest(today=None, trace=QUIET):
    """porte (S9) -> pipeline (S3) -> graphe -> chunks (S4) -> une collection Chroma par rôle (S9).
    Les vecteurs sont calculés une seule fois puis répartis entre les rôles."""
    today = today or config.today()
    trace.step("S9 · Porte d'ingestion (data/inbox/)")
    accepted, quarantined = screen_inbox(trace)
    g, notes, report = kg.ingest(extra_notes=accepted, today=today, trace=trace)
    kg.save_graph(g)
    trace.step("S4 · Chunking (fenêtre) et embeddings (e5)")
    chunks = chunks_window(notes)
    vectors = embed_passages([c["search_text"] for c in chunks])
    save_chunks(chunks)
    trace.show("chunks", f"{len(chunks)} chunks de {len(notes)} notes, vecteurs de dimension {len(vectors[0])}")
    trace.step("S9 · Un index par rôle (filtre à l'index)")
    roles = {}
    for role in config.ROLES:
        keep = [i for i, c in enumerate(chunks) if allow(role, c, today)]
        build_index([chunks[i] for i in keep], f"chunks_{role}", [vectors[i] for i in keep])
        roles[role] = {"notes": len({chunks[i]["note"] for i in keep}), "chunks": len(keep)}
        trace.show(role, f"{roles[role]['notes']} notes, {roles[role]['chunks']} chunks")
    report.update({"accepted": [n["id"] for n in accepted],
                   "quarantined": {n["id"]: n.get("reasons", []) for n in quarantined},
                   "roles": roles, "chunks": len(chunks), "embed_model": config.EMBED_MODEL})
    (config.STORAGE / config.REPORT_FILE).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def load_report():
    path = config.STORAGE / config.REPORT_FILE
    if not path.exists():
        raise FileNotFoundError(f"Rapport absent ({path}). Lancer d'abord : python main.py --ingest")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 4. tous les chemins filtrés
def graph_for_role(g, role):
    """Le graphe vu par un rôle : les nœuds note interdits disparaissent (l'annuaire reste public)."""
    allowed = allowed_roles(role)
    hidden = [n for n, d in g.nodes(data=True) if d["kind"] == "note" and d.get("role") not in allowed]
    view = g.copy()
    view.remove_nodes_from(hidden)
    return view


def notes_visible(g, role):
    return {d["name"] for _, d in graph_for_role(g, role).nodes(data=True) if d["kind"] == "note"}


class Assistant:
    """L'assistant d'UN rôle : son index de notes, son BM25, sa vue du graphe. Le repli du routeur
    (graphe -> notes) passe par le même retriever : il ne peut pas contourner le filtre."""

    def __init__(self, role, g=None):
        if role not in config.ROLES:
            raise ValueError(f"rôle inconnu : {role}")
        self.role = role
        g = g if g is not None else kg.load_graph()
        self.graph = graph_for_role(g, role)
        self.lex = Lexicon(self.graph)
        self.retriever = Retriever.for_index(f"chunks_{role}")

    def ask(self, question, trace=QUIET):
        trace.step("S9 · Accès")
        trace.show("rôle", f"{self.role} -> notes {sorted(allowed_roles(self.role))}")
        trace.show("index", f"chunks_{self.role} ({len(self.retriever.chunks)} chunks)")
        res = hybrid_answer(question, self.retriever, self.lex, trace)
        res["role"] = self.role
        return res


def secure_answer(question, role, trace=QUIET):
    """Point d'entrée de main.py. Rôle inconnu -> abstention, sans rien chercher."""
    if role not in config.ROLES:
        return {"question": question, "text": config.ABSTAIN, "abstained": True, "reason": "rôle inconnu",
                "route": None, "role": role}
    return Assistant(role).ask(question, trace)


# ---------------------------------------------------------------- 5. le gold set comme contrôle de sécurité
def evaluate_roles(gold, roles=None, progress=False):
    """Chaque rôle sur le même gold set. Une question dont la note est interdite au rôle devient
    une abstention attendue ; citer une note interdite est une FUITE (KPI-03)."""
    from src.S7_evaluation import evaluate
    g = kg.load_graph()
    out = {}
    for role in roles or config.ROLES:
        a = Assistant(role, g)
        out[role] = evaluate(gold, a.ask, allowed_notes=notes_visible(g, role), progress=progress)
    return out


# ---------------------------------------------------------------- 6. souveraineté (FR-07)
def egress_report():
    """Ce qui sortirait de la machine : rien, si l'URL du LLM est locale. Sinon, le client refuse."""
    rows = [("LLM", config.OLLAMA_URL, _local(config.OLLAMA_URL)),
            ("Embeddings", config.EMBED_MODEL + " (CPU, cache local)", True),
            ("Reranker", config.RERANK_MODEL + " (CPU, cache local)", True),
            ("Graphe + Chroma", str(config.STORAGE), True)]
    try:
        llm.check_local("https://api.example.com")
        refused = False
    except llm.LLMError:
        refused = True
    return rows, refused


def _local(url):
    try:
        llm.check_local(url)
        return True
    except llm.LLMError:
        return False


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gold", action="store_true")
    p.add_argument("--ask")
    p.add_argument("--role", default=config.DEFAULT_ROLE)
    p.add_argument("--egress", action="store_true")
    a = p.parse_args(argv)
    if a.egress:
        rows, refused = egress_report()
        for name, where, local in rows:
            print(f"  {name:<16} {where:<60} {'local' if local else 'SORTIE DE LA MACHINE'}")
        print(f"  URL non locale refusée par llm_client : {refused}")
        return 0
    if a.ask:
        res = secure_answer(a.ask, a.role, Trace(True))
        print("\nRéponse :", res["text"])
        return 0
    if a.gold:
        from src.S4_vector_index import load_gold
        from src.S7_evaluation import report
        for role, (rows, m) in evaluate_roles(load_gold(config.EVAL / "gold_extended.jsonl"), progress=True).items():
            report(rows, m, f"rôle {role}")
        return 0
    r = ingest(trace=Trace(True))
    print("\nQuarantaine :", r["quarantined"] or "aucune")
    print("Acceptées   :", r["accepted"] or "aucune")
    print("Purgées     :", r["purged"] or "aucune")
    return 0


if __name__ == "__main__":
    sys.exit(main())
