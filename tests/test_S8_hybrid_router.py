import pytest

from src import S3_ingestion_kg as kg
from src.S8_hybrid_router import (Lexicon, answer, evaluate_routing, graph_facts, render_graph_citations, route,
                                  signals)
from src.S5_rag_chain import Retriever


@pytest.fixture(scope="module")
def lex():
    g, _, _ = kg.ingest()
    return Lexicon(g)


def test_signals_find_entities_despite_accents(lex):
    s = signals("Qui coordonne la filiere genie electrique ?", lex)
    assert s["filieres"] == ["Génie Électrique"] and s["who"] and s["coord"]
    assert signals("Où est le bureau de Kettani ?", lex)["persons"] == ["Mehdi Kettani"]   # nom de famille seul


def test_routing_set_offline(lex):
    rows = evaluate_routing(lex)
    assert sum(r["route_ok"] for r in rows) == len(rows) == 13          # KPI-02


def test_notes_questions_stay_on_notes(lex):
    for q in ["Quelle note faut-il pour valider un module ?", "Comment obtenir de l'aide informatique ?",
              "Qui est le président du BDE ?"]:
        assert route(q, lex)[0] == "notes"


def test_graph_facts_multi_hop(lex):
    r, sig, facts = route("Qui enseigne Aérodynamique et où est son bureau ?", lex)
    assert r == "graph" and "Mehdi Kettani" in facts[0]["text"] and "D-210" in facts[0]["text"]
    assert facts[0]["files"] == ["modules.csv", "contacts.csv", "salles.csv"]
    assert route("Qui préside le jury de délibération et où est son bureau ?", lex)[0] == "both"


def test_graph_citations_are_rendered_as_files():
    facts = [{"cite": "source: graph#1", "files": ["contacts.csv", "salles.csv"], "text": "x"}]
    assert render_graph_citations("Bureau A-201 [source: graph#1].", facts) == \
        "Bureau A-201 [graph: contacts.csv, salles.csv]."


@pytest.mark.llm
def test_graph_answer_is_written_by_llm_and_cited(lex, ingested):
    res = answer("Qui coordonne la filière Génie Électrique ?", Retriever.for_index("chunks_staff"), lex)
    assert res["route"] == "graph" and not res["abstained"]
    assert "Sara Ouazzani" in res["text"] and "[graph:" in res["text"]
