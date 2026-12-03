from datetime import date

import pytest

from src import S3_ingestion_kg as kg


@pytest.fixture(scope="module")
def graph():
    g, notes, report = kg.ingest()
    return g, notes, report


def test_reference_counts_after_clean_load(graph):
    g, notes, report = graph
    assert (report["nodes"], report["edges"]) == (84, 104)       # docs/S3 : après la purge FR-02
    assert report["orphans"] == []
    assert len(report["duplicates"]) == 1 and "Amine Berrada" in report["duplicates"][0]


def test_freshness_purges_stale_note(graph):
    g, notes, report = graph
    assert any(p.startswith("transport") for p in report["purged"])
    assert kg.find(g, "note", "transport") is None
    assert "transport" not in [n["id"] for n in notes]


def test_freshness_replay_at_earlier_date():
    g, _, report = kg.ingest(today=date(2025, 12, 1))          # transport n'a que 174 jours
    assert report["purged"] == [] and (report["nodes"], report["edges"]) == (85, 105)


def test_load_is_idempotent(graph):
    g, notes, _ = graph
    records = kg.normalize(kg.extract(kg.collect()), {"rejected": [], "duplicates": []})
    records = kg.enrich(records, {"purged": []}, date(2026, 12, 3))
    kg.load(records, g)                                         # on recharge dans le même graphe
    assert (g.number_of_nodes(), g.number_of_edges()) == (84, 104)


def test_ontology_rejects_nonsense_edge(graph):
    g, *_ = graph
    with pytest.raises(ValueError):
        kg.add_edge(g, kg.nid("note", "wifi"), "OFFICE_IN", kg.nid("room", "A-104"), "test")


def test_accented_display_name_wins(graph):
    g, *_ = graph
    assert g.nodes[kg.nid("service", "scolarite")]["name"] == "Scolarité"
    assert g.nodes[kg.nid("filiere", "genie electrique")]["name"] == "Génie Électrique"


def test_competency_questions(graph):
    g, *_ = graph
    assert [p["person"] for p in kg.contact_for(g, "bourses")] == ["Hind Chraibi"]
    assert kg.contact_for(g, "parking") == []                   # pas de chemin -> je ne sais pas
    assert kg.office_of(g, "Karim Tazi")["bureau"] == "A-201"
    assert kg.office_of(g, "Karim Tazi")["batiment"] == "A"
    assert kg.notes_about(g, "examens") == ["examens"]
    assert [p["person"] for p in kg.teacher_of(g, "Aérodynamique")] == ["Mehdi Kettani"]
    assert set(kg.prerequisites(g, "Systèmes embarqués")) == {"Électronique analogique", "Algorithmique"}
    assert kg.prerequisites(g, "Gestion des connaissances", transitive=True) == ["Bases de données", "Algorithmique"]
    assert [p["person"] for p in kg.coordinator_of(g, "Genie electrique")] == ["Sara Ouazzani"]
    assert set(kg.modules_taught(g, "Leila Benjelloun")) == {"Bases de données", "Gestion des connaissances"}
    assert set(kg.topics_of(g, "Youssef Alami")) == {"WiFi", "Support"}


def test_save_and_load_roundtrip(graph, tmp_path):
    g, *_ = graph
    path = kg.save_graph(g, tmp_path / "kg.json")
    g2 = kg.load_graph(path)
    assert (g2.number_of_nodes(), g2.number_of_edges()) == (g.number_of_nodes(), g.number_of_edges())
    assert kg.office_of(g2, "Karim Tazi")["bureau"] == "A-201"
