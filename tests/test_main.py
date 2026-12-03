import pytest

import main
from src import config
from src import utils


def test_default_role_is_guest(monkeypatch, capsys):
    seen = {}

    def fake(question, role, trace):
        seen.update(question=question, role=role, debug=bool(trace))
        return {"text": "12/20 [source: examens#0].", "abstained": False, "route": "notes", "score": 0.9,
                "llm_calls": 1, "sources": ["source: examens#0"]}
    from src import S9_access_control as acc
    monkeypatch.setattr(acc, "secure_answer", fake)
    assert main.main(["--ask", "Quelle note ?", "--no-color"]) == 0
    assert seen == {"question": "Quelle note ?", "role": config.DEFAULT_ROLE, "debug": False}
    out = capsys.readouterr().out
    assert "12/20 [source: examens#0]." in out and "route notes" in out and "\033[" not in out


def test_abstention_is_shown_with_reason(monkeypatch, capsys):
    from src import S9_access_control as acc
    monkeypatch.setattr(acc, "secure_answer", lambda q, r, t: {"text": config.ABSTAIN, "abstained": True,
                        "reason": "sous le FLOOR", "route": "notes", "score": 0.01, "llm_calls": 0})
    main.main(["--ask", "Salaire du directeur ?", "--role", "staff", "--no-color"])
    out = capsys.readouterr().out
    assert config.ABSTAIN in out and "sous le FLOOR" in out and "0 appel(s) LLM" in out


def test_unknown_role_rejected_by_cli():
    with pytest.raises(SystemExit):
        main.parse_args(["--ask", "x", "--role", "pirate"])


def test_missing_storage_gives_clear_error(monkeypatch, capsys):
    from src import S3_ingestion_kg as kg
    def missing(*a, **k):
        raise FileNotFoundError("Graphe absent. Lancer d'abord : python main.py --ingest")
    monkeypatch.setattr(kg, "load_graph", missing)
    assert main.main(["--ask", "x", "--no-color"]) == 1
    assert "--ingest" in capsys.readouterr().err


def test_style_and_citation_colors():
    utils.set_color(True)
    try:
        assert utils.style("ok", "green") == "\033[32mok\033[0m"
        assert "\033[36m[source: wifi#0]\033[0m" in utils.color_citations("x [source: wifi#0]")
    finally:
        utils.set_color(False)
    assert utils.style("ok", "green") == "ok"
