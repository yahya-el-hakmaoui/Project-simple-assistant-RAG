import pytest

from src import config
from src.S5_rag_chain import Retriever, build_messages, coverage, rerank, retrieve, rrf, chain


def test_rrf_by_hand():
    fused = dict((cid, s) for s, cid in rrf([(0.9, "a"), (0.8, "b")], [(5.0, "b"), (1.0, "c")], k=60))
    assert fused["b"] == round(1 / 62 + 1 / 61, 4)          # trouvé par les deux -> en tête
    assert max(fused, key=fused.get) == "b"


def test_lexical_reranker_reads_question_and_chunk():
    chunks = [{"id": "x#0", "search_text": "Le restaurant est au bâtiment C.", "topic": "restauration"},
              {"id": "wifi#0", "search_text": "Les visiteurs utilisent le mot de passe aiac@2026.", "topic": "wifi"}]
    top = rerank("mot de passe des visiteurs", chunks, top=1, method="lexical")
    assert top[0][1]["id"] == "wifi#0" and top[0][0] == coverage("mot de passe des visiteurs", chunks[1])


def test_prompt_rules_in_system_sources_in_user():
    msgs = build_messages("Q ?", [{"cite": "source: wifi#0", "text": "T"}])
    assert msgs[0]["role"] == "system" and "UNIQUEMENT" in msgs[0]["content"] and config.ABSTAIN in msgs[0]["content"]
    assert msgs[1]["content"].startswith("Sources :\n[source: wifi#0] T") and msgs[1]["content"].endswith("Question : Q ?")


def test_hybrid_retrieval(ingested):
    r = Retriever.for_index("chunks_guest")
    assert r.by_keywords("aiac@2026")[0][1].startswith("wifi#")                 # BM25 : code exact
    assert "wifi" in [cid.split("#")[0] for _, cid in r.by_meaning("code internet des invités", 3)]
    top = retrieve("Quel est le mot de passe WiFi des visiteurs ?", r)
    assert top[0][1]["note"] == "wifi" and top[0][0] > config.FLOOR


@pytest.mark.llm
def test_chain_answer_is_grounded(ingested):
    out = chain("Quel est le mot de passe WiFi des visiteurs ?", Retriever.for_index("chunks_guest"))
    assert "aiac@2026" in out["text"] and "wifi#" in out["text"]
