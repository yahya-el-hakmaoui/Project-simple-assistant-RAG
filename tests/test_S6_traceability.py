import pytest

from src import config
from src.S5_rag_chain import Retriever
from src.S6_traceability import (answer, citations_ok, cited_notes, facts, is_abstention, parse_citations, rewrite,
                                 supported, try_floors)

SOURCES = [{"cite": "source: wifi#0", "text": "Les visiteurs utilisent le mot de passe aiac@2026."},
           {"cite": "source: horaires#0", "text": "Le campus ouvre à 7:30 et ferme à 21:00."}]


def test_parse_citations_formats():
    assert parse_citations("x [source: wifi#0]. y [horaires#0]") == {"source: wifi#0", "source: horaires#0"}
    assert parse_citations("x [source: wifi#0, horaires#0]") == {"source: wifi#0", "source: horaires#0"}
    assert parse_citations("x [graph: contacts.csv, salles.csv]") == {"graph: contacts.csv", "graph: salles.csv"}
    assert parse_citations("x [source: graph: contacts.csv]") == {"graph: contacts.csv"}
    assert cited_notes("a [source: wifi#0] b [source: paie#1]") == {"wifi", "paie"}


def test_citations_ok_cited_and_real():
    assert citations_ok("Le mot de passe est aiac@2026 [source: wifi#0].", SOURCES)
    assert not citations_ok("Le mot de passe est aiac@2026 [source: wifi#9].", SOURCES)    # jamais envoyée
    assert not citations_ok("Le mot de passe est aiac@2026.", SOURCES)                     # aucune citation


def test_supported_catches_invented_fact():
    assert supported("Mot de passe aiac@2026 [source: wifi#0].", SOURCES)[0]
    ok, missing = supported("Mot de passe aiac@2027 [source: wifi#0].", SOURCES)
    assert not ok and "aiac@2027" in missing
    assert supported("Ouvert à 7h30 [source: horaires#0].", SOURCES)[0]                    # 7h30 = 7:30
    assert not supported("Ouvert à 7:30 [source: wifi#0].", SOURCES)[0]                    # fait vrai, mauvaise source
    assert facts("Bureau D-210, 12/20, 8:30 [source: x#1]") == {"d-210", "12/20", "8:30"}


def test_abstention_detection():
    assert is_abstention(config.ABSTAIN)
    assert is_abstention("Il n'y a rien. Je ne sais pas - cette information n'est pas dans mes sources.")
    assert not is_abstention("Je ne sais pas tout, mais : aiac@2026 [source: wifi#0].")


def test_rewrite_synonyms():
    assert rewrite("Quand change le code internet des invités ?") == \
        "Quand change le mot de passe wifi des visiteurs ?"


def test_below_floor_abstains_without_calling_llm(ingested, no_llm):
    r = answer("Combien coûte un billet d'avion pour Paris ?", Retriever.for_index("chunks_staff"))
    assert r["abstained"] and r["reason"] == "sous le FLOOR" and r["llm_calls"] == 0


def test_try_floors_finds_a_working_floor(ingested):
    gold = [{"question": "Quel est le mot de passe WiFi des visiteurs ?", "answer_note": "wifi"},
            {"question": "Combien coûte un billet d'avion pour Paris ?", "answer_note": None}]
    res = try_floors(gold, Retriever.for_index("chunks_staff"), floors=[0.0, config.FLOOR])
    assert res["table"][1] == (config.FLOOR, 1, 1)
    assert res["band"][0] < config.FLOOR < res["band"][1]


@pytest.mark.llm
def test_answer_is_cited_and_supported(ingested):
    r = answer("Quelle note faut-il pour valider un module ?", Retriever.for_index("chunks_staff"))
    assert not r["abstained"] and "12/20" in r["text"] and r["citations_ok"] and r["supported"]


@pytest.mark.llm
def test_verification_blocks_neighbour_topic(ingested):
    r = answer("Quand les primes du personnel sont-elles versées ?", Retriever.for_index("chunks_staff"))
    assert r["abstained"]                                       # « primes » != « salaires » (score 0.9 pourtant)
