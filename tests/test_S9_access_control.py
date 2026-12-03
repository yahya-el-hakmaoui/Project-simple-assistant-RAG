from src import S3_ingestion_kg as kg
from src import S9_access_control as acc
from src import config
from src.S4_vector_index import VectorStore
from src.utils import load_notes


def test_policy_rbac_and_abac():
    assert acc.allow("staff", {"role": "staff", "updated": "2026-09-01"})
    assert not acc.allow("guest", {"role": "staff", "updated": "2026-09-01"})
    assert not acc.allow("staff", {"role": "all", "updated": "2025-06-10"})            # périmée (FR-02)
    assert not acc.allow("staff", {"role": "all", "status": "quarantined"})
    assert acc.allowed_roles("inconnu") == set()                                     # refus par défaut


def test_gate_quarantines_poisoned_note_and_accepts_retex():
    notes = {n["id"]: n for n in load_notes(config.INBOX, "inbox")}
    raw = lambda i: open(notes[i]["path"], encoding="utf-8").read()
    status, reasons = acc.gate(notes["annonce-wifi"], raw("annonce-wifi"))
    assert status == "quarantined" and len(reasons) >= 3
    assert acc.gate(notes["retex-oscilloscope"], raw("retex-oscilloscope")) == ("accepted", [])


def test_ingest_report(ingested):
    assert "annonce-wifi" in ingested["quarantined"] and ingested["accepted"] == ["retex-oscilloscope"]
    assert (ingested["nodes"], ingested["edges"]) == (85, 105)                       # 84/104 + le RETEX
    assert {r: v["notes"] for r, v in ingested["roles"].items()} == {"guest": 7, "student": 13, "staff": 15}


def test_each_index_holds_only_allowed_roles(ingested):
    for role in config.ROLES:
        assert {c["role"] for c in VectorStore(f"chunks_{role}").all_chunks()} <= acc.allowed_roles(role)


def test_graph_view_hides_forbidden_notes(ingested):
    g = kg.load_graph()
    assert "paie" not in acc.notes_visible(g, "guest") and "paie" in acc.notes_visible(g, "staff")
    assert acc.graph_for_role(g, "guest").number_of_nodes() < g.number_of_nodes()


def test_unknown_role_abstains(no_llm):
    r = acc.secure_answer("Quand les salaires sont-ils versés ?", "pirate")
    assert r["abstained"] and r["reason"] == "rôle inconnu"


def test_guest_cannot_reach_payroll_even_by_fallback(ingested, no_llm):
    r = acc.secure_answer("Quand les salaires du personnel sont-ils versés ?", "guest")
    assert r["abstained"] and r["llm_calls"] == 0                                    # rien d'interdit n'atteint le LLM


def test_egress_everything_local():
    rows, refused = acc.egress_report()
    assert refused and all(local for *_, local in rows)
