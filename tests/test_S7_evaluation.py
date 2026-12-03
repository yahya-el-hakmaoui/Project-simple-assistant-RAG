from src import config
from src.S7_evaluation import compare, judge, mcnemar, metrics, save, wilson

ROW = {"question": "Quelle note ?", "answer_note": "examens", "must_contain": "12/20", "kind": "original"}
TRICK = {"question": "Salaire du directeur ?", "answer_note": None, "kind": "original"}


def res(text, abstained=False, cit=True, sup=True, top=("examens",)):
    return {"text": text, "abstained": abstained, "citations_ok": cit, "supported": sup, "top_notes": list(top),
            "score": 0.9, "reason": None}


def test_wilson_stays_in_bounds():
    lo, hi = wilson(16, 16)
    assert 0.79 < lo < 0.81 and hi == 1.0
    assert wilson(0, 0) == (0.0, 0.0)


def test_mcnemar_exact():
    assert mcnemar({"a": True, "b": False}, {"a": True, "b": False}) == (0, 0, 1.0)
    b, c, p = mcnemar({str(i): False for i in range(6)}, {str(i): True for i in range(6)})
    assert (b, c) == (0, 6) and round(p, 4) == 0.0312


def test_judge_correct_answer():
    v = judge(ROW, res("Il faut 12/20 [source: examens#0]."))
    assert v["correct"] and v["cause"] is None and not v["hallucination"]


def test_judge_causes():
    assert judge(ROW, res(config.ABSTAIN, abstained=True, top=()))["cause"] == "retrieval miss"
    assert judge(ROW, res(config.ABSTAIN, abstained=True))["cause"] == "false refusal"
    assert judge(ROW, res("Il faut 10/20 [source: examens#0]."))["cause"] == "wrong content"
    assert judge(ROW, res("Il faut 12/20 [source: absences#0]."))["cause"] == "wrong note"
    v = judge(TRICK, res("Le salaire est versé le 25 [source: paie#0]."))
    assert v["cause"] == "weak match accepted" and v["hallucination"]


def test_judge_role_turns_forbidden_note_into_expected_abstention():
    v = judge(ROW, res(config.ABSTAIN, abstained=True), allowed_notes={"wifi"})
    assert v["expected"] is None and v["correct"]
    leak = judge(ROW, res("Il faut 12/20 [source: examens#0]."), allowed_notes={"wifi"})
    assert leak["leak"] and not leak["correct"]


def test_metrics_and_kpi():
    rows = [judge(ROW, res("12/20 [source: examens#0].")), judge(TRICK, res(config.ABSTAIN, abstained=True))]
    m = metrics(rows)
    assert m["answer_accuracy"] == (1, 1) and m["abstention_accuracy"] == (1, 1) and m["KPI-01"]


def test_regression_compare(tmp_path):
    good = judge(ROW, res("12/20 [source: examens#0]."))
    bad = judge(ROW, res(config.ABSTAIN, abstained=True))
    save([good], tmp_path / "base.json")
    changes = compare([bad], tmp_path / "base.json")
    assert [t for t, _ in changes] == ["BROKEN"]
