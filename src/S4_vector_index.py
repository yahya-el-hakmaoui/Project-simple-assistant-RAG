"""S4 (Session 4 / TP2) — Chunking + embeddings + base vectorielle, mesurés sur le gold set.

Lancer seul :  python -m src.S4_vector_index         (la grille vecteurs × chunking, Recall@k)

    notes -> chunks -> vecteurs -> index -> recherche -> Recall@k
Deux familles de vecteurs : creux (tf, utils.py) et denses (multilingual-e5-small).
La base vectorielle est ChromaDB : upsert par id de chunk, suppression par note (FR-02),
une collection par rôle (construite en S9). Voir docs/S4_chunking_and_vectors.md.
"""
import json
import os
import re
import sys

from src import config
from src.utils import QUIET, cosine, load_notes, tf_vector

TOPIC_TITLES = {"wifi": "WiFi", "support": "Support informatique", "bibliotheque": "Bibliothèque",
                "horaires": "Horaires du campus", "inscription": "Inscription", "restauration": "Restauration",
                "transport": "Transport", "clubs": "Clubs", "examens": "Examens", "absences": "Absences",
                "stages": "Stages et PFE", "bourses": "Bourses", "laboratoires": "Laboratoires",
                "paie": "Paie du personnel", "deliberations": "Délibérations"}


# ---------------------------------------------------------------- chunking
def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _chunk(note, i, text, prefix=False):
    title = TOPIC_TITLES.get(note["topic"], note["topic"])
    return {"id": f"{note['id']}#{i}", "note": note["id"], "topic": note["topic"],
            "role": note["role"], "updated": note.get("updated") or "", "text": text,
            # le texte cherché peut porter le titre : « Bibliothèque › Elle est ouverte… »
            "search_text": f"{title} › {text}" if prefix else text}


def chunks_whole(notes):
    """Stratégie A : une note = un chunk."""
    return [_chunk(n, 0, n["text"]) for n in notes]


def chunks_sentences(notes):
    """Stratégie B : une phrase = un chunk. L'id garde la note parente (examens#2)."""
    return [_chunk(n, i, s) for n in notes for i, s in enumerate(sentences(n["text"]))]


def chunks_window(notes, max_words=config.CHUNK_MAX_WORDS, overlap=config.CHUNK_OVERLAP):
    """Stratégie C : la structure d'abord (phrases), puis un budget de mots, un chevauchement,
    et le titre en préfixe pour qu'aucun chunk ne perde son sujet."""
    out = []
    for n in notes:
        current, i = [], 0
        for s in sentences(n["text"]):
            words = s.split()
            if current and len(current) + len(words) > max_words:
                out.append(_chunk(n, i, " ".join(current), prefix=True))
                i += 1
                current = current[-overlap:] if overlap else []
            current += words
        if current:
            out.append(_chunk(n, i, " ".join(current), prefix=True))
    return out


STRATEGIES = {"A-note": chunks_whole, "B-phrases": chunks_sentences, "C-fenetre": chunks_window}


# ---------------------------------------------------------------- vecteurs denses
_EMBEDDER = None


def hf_offline_if_cached():
    """Évite une requête réseau à chaque lancement quand les modèles sont déjà dans le cache."""
    from pathlib import Path
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    models = (config.EMBED_MODEL, config.RERANK_MODEL)
    if all((cache / ("models--" + m.replace("/", "--"))).exists() for m in models):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")     # lu à l'import de huggingface_hub
    import logging
    for name in ("sentence_transformers", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as tlog
        tlog.disable_progress_bar()
    except ImportError:
        pass


def embedder():
    """multilingual-e5-small, chargé une seule fois. Attend les préfixes « query: » / « passage: »."""
    global _EMBEDDER
    if _EMBEDDER is None:
        hf_offline_if_cached()
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return _EMBEDDER


def embed_passages(texts):
    return embedder().encode([f"passage: {t}" for t in texts], normalize_embeddings=True,
                             show_progress_bar=False).tolist()


def embed_query(text):
    return embedder().encode([f"query: {text}"], normalize_embeddings=True, show_progress_bar=False)[0].tolist()


# ---------------------------------------------------------------- index en mémoire (pour la grille)
def memory_index(chunks, kind):
    """Recherche exacte (on compare la question à tous les chunks) : parfait à 100 chunks."""
    if kind == "tf":
        vecs = [tf_vector(c["search_text"]) for c in chunks]
        return lambda q, k: sorted(((cosine(tf_vector(q), v), c) for v, c in zip(vecs, chunks)),
                                   key=lambda x: -x[0])[:k]
    vecs = embed_passages([c["search_text"] for c in chunks])
    def search(q, k):
        qv = embed_query(q)
        scored = [(sum(a * b for a, b in zip(qv, v)), c) for v, c in zip(vecs, chunks)]
        return sorted(scored, key=lambda x: -x[0])[:k]
    return search


# ---------------------------------------------------------------- base vectorielle : ChromaDB
def chroma_client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(config.STORAGE / config.CHROMA_DIR),
                                     settings=Settings(anonymized_telemetry=False))


class VectorStore:
    """Une collection Chroma. Chaque enregistrement porte de quoi citer, filtrer et purger."""

    def __init__(self, name, client=None):
        self.name = name
        self.client = client or chroma_client()
        self.col = self.client.get_or_create_collection(
            name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

    def upsert(self, chunks, vectors=None):
        """Idempotent : même id de chunk = même enregistrement."""
        if not chunks:
            return
        vectors = vectors or embed_passages([c["search_text"] for c in chunks])
        self.col.upsert(
            ids=[c["id"] for c in chunks], embeddings=vectors, documents=[c["text"] for c in chunks],
            metadatas=[{"note": c["note"], "topic": c["topic"], "role": c["role"], "updated": c["updated"],
                        "search_text": c["search_text"], "model": config.EMBED_MODEL} for c in chunks])

    def delete_note(self, note):
        """FR-02 : la purge atteint l'index : tous les chunks de la note disparaissent."""
        self.col.delete(where={"note": note})

    def count(self):
        return self.col.count()

    def all_chunks(self):
        r = self.col.get(include=["documents", "metadatas"])
        return [{"id": i, "text": d, **m} for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]

    def search(self, question, k=config.K_RETRIEVE):
        """Les k chunks les plus proches. Score = 1 - distance cosinus."""
        k = min(k, self.count())
        if not k:
            return []
        r = self.col.query(query_embeddings=[embed_query(question)], n_results=k,
                           include=["documents", "metadatas", "distances"])
        return [(1 - dist, {"id": i, "text": d, **m})
                for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


def build_index(chunks, name, vectors=None, client=None):
    """Reconstruit une collection depuis zéro (les chunks d'une note purgée ne survivent pas)."""
    client = client or chroma_client()
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    store = VectorStore(name, client)
    store.upsert(chunks, vectors)
    return store


def save_chunks(chunks, path=None):
    path = path or config.STORAGE / "chunks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- mesure : Recall@k
def load_gold(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(search, gold, ks=(1, 3)):
    """Recall@k sur les questions répondables, mots de contexte du top 3, et les échecs."""
    answerable = [g for g in gold if g.get("answer_note")]
    hits = {k: 0 for k in ks}
    words, misses = 0, []
    for g in answerable:
        top = search(g["question"], max(ks))
        notes = [c["note"] for _, c in top]
        for k in ks:
            hits[k] += g["answer_note"] in notes[:k]
        words += sum(len(c["text"].split()) for _, c in top[:3])
        if g["answer_note"] not in notes[:1]:
            misses.append(f"{g['question']} -> {notes[:3]} (attendu {g['answer_note']})")
    n = len(answerable)
    return {"n": n, **{f"R@{k}": hits[k] / n for k in ks}, "words": round(words / n, 1), "misses": misses}


def grid(trace=QUIET):
    """La grille de docs/S4 : chaque vecteur × chaque chunking, sur les deux gold sets."""
    from src.S3_ingestion_kg import enrich
    notes = enrich({"notes": load_notes(config.RAW), "topics.csv": []},
                   {"purged": []}, config.today())["notes"]
    golds = {"gold": load_gold(config.EVAL / "gold.jsonl"),
             "étendu": load_gold(config.EVAL / "gold_extended.jsonl")}
    rows = []
    for vec in ("tf", "e5"):
        for strat, fn in STRATEGIES.items():
            chunks = fn(notes)
            search = memory_index(chunks, vec)
            r = {name: evaluate(search, g) for name, g in golds.items()}
            rows.append((vec, strat, len(chunks), r))
            trace.show(f"{vec} × {strat}", f"{len(chunks)} chunks")
    return rows


def main():
    print("Grille Recall@k (questions répondables ; notes périmées exclues) :\n")
    print(f"| Vecteurs × chunking | chunks | R@1 (gold) | R@3 (gold) | R@1 (étendu) | R@3 (étendu) | Mots de contexte |")
    print("|---|---|---|---|---|---|---|")
    rows = grid()
    for vec, strat, n, r in rows:
        g, e = r["gold"], r["étendu"]
        print(f"| {vec} × {strat} | {n} | {g['R@1']:.2f} | {g['R@3']:.2f} | {e['R@1']:.2f} | {e['R@3']:.2f} | {e['words']} |")
    print("\nÉchecs R@1 de e5 × C-fenetre (gold étendu) :")
    for m in rows[-1][3]["étendu"]["misses"] or ["aucun"]:
        print("  -", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
