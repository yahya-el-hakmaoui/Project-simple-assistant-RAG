from datetime import date

from src import S10_capstone as cap


def test_metric_lines():
    m = {"citation_rate": (18, 18), "supported_rate": (18, 18), "abstention_accuracy": (7, 7),
         "answer_accuracy": (18, 20), "KPI-01": True}
    assert cap.fr01(m)[0] and cap.fr04(m)[0] and cap.kpi01(m)[0]
    assert not cap.fr04({**m, "abstention_accuracy": (6, 7)})[0]


def test_routing_lines():
    rows = [{"expected": "graph", "route_ok": True, "answer_ok": True}] * 9 + \
           [{"expected": "notes", "route_ok": False, "answer_ok": True}]
    assert cap.kpi02(rows)[0] and cap.fr05(rows)[0]


def test_ingestion_lines(ingested):
    ok, evidence = cap.fr02(date(2026, 12, 3))
    assert ok and "transport" in evidence
    assert cap.fr03(ingested)[0]
    assert cap.fr06(ingested)[0]
    assert cap.fr07()[0]


def test_kpi03_counts_leaks():
    assert cap.kpi03({"guest": ([], {"leaks": (0, 27)}), "staff": ([], {"leaks": (0, 27)})})[0]
    assert not cap.kpi03({"guest": ([], {"leaks": (1, 27)})})[0]
