from src import config
from src.S4_vector_index import (VectorStore, chunks_sentences, chunks_whole, chunks_window, evaluate, load_gold,
                                 memory_index)
from src.utils import load_notes

NOTES = [n for n in load_notes(config.RAW) if n["id"] != "transport"]


def test_chunk_ids_keep_parent_note():
    assert {c["id"] for c in chunks_whole(NOTES)} == {f"{n['id']}#0" for n in NOTES}
    sents = [c for c in chunks_sentences(NOTES) if c["note"] == "wifi"]
    assert [c["id"] for c in sents][:2] == ["wifi#0", "wifi#1"]


def test_window_budget_overlap_and_title():
    chunks = [c for c in chunks_window(NOTES, max_words=40, overlap=8) if c["note"] == "wifi"]
    assert len(chunks) == 2
    assert chunks[0]["search_text"].startswith("WiFi › ")
    assert chunks[0]["text"].split()[-8:] == chunks[1]["text"].split()[:8]      # chevauchement de 8 mots


def test_recall_tf_baseline_on_gold():
    r = evaluate(memory_index(chunks_window(NOTES), "tf"), load_gold(config.EVAL / "gold.jsonl"))
    assert r["n"] == 7 and r["R@3"] == 1.0


def test_vectorstore_dense_search_and_purge(ingested):
    store = VectorStore("chunks_staff")
    assert store.count() == ingested["roles"]["staff"]["chunks"]
    score, best = store.search("code internet des invités", 3)[0]
    assert best["note"] == "wifi" and 0 < score <= 1                             # dense : paraphrase retrouvée
    assert {"note", "role", "updated", "model"} <= set(best)


def test_upsert_is_idempotent_and_delete_by_note():
    store = VectorStore("chunks_test_tmp")
    chunks = chunks_window([n for n in NOTES if n["id"] in ("wifi", "paie")])
    store.upsert(chunks)
    store.upsert(chunks)
    assert store.count() == len(chunks)
    store.delete_note("paie")
    assert {c["note"] for c in store.all_chunks()} == {"wifi"}
    store.client.delete_collection("chunks_test_tmp")
