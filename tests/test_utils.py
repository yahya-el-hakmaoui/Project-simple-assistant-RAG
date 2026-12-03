from datetime import date

from src import config
from src.utils import Trace, age_days, cosine, key, parse_note, tf_vector, tokens


def test_key_ignores_case_spaces_and_accents():
    assert key(" Scolarité ") == key("scolarite") == key("SCOLARITE") == "scolarite"
    assert key("Genie  Electrique") == key("Génie Électrique")


def test_tokens_french_analyzer():
    t = tokens("Les visiteurs utilisent le mot de passe aiac@2026, bureau D-210, note 12/20 à 8:30.")
    assert "aiac@2026" in t and "d-210" in t and "12/20" in t and "8:30" in t   # codes gardés entiers
    assert "les" not in t and "le" not in t                                     # mots vides retirés
    assert "visiteur" in t                                                       # pluriel racinisé


def test_parse_note_header_and_body():
    meta, body = parse_note(config.RAW / "paie.md")
    assert meta["topic"] == "paie" and meta["role"] == "staff" and meta["updated"] == "2026-01-15"
    assert body.startswith("Les salaires du personnel")


def test_age_days():
    assert age_days("2026-12-01", date(2026, 12, 3)) == 2
    assert age_days(None, date(2026, 12, 3)) is None
    assert age_days("pas une date", date(2026, 12, 3)) is None


def test_cosine():
    assert abs(cosine(tf_vector("wifi visiteurs"), tf_vector("wifi visiteurs")) - 1.0) < 1e-9
    assert cosine(tf_vector("wifi"), tf_vector("restaurant")) == 0.0


def test_trace_is_silent_when_disabled(capsys):
    t = Trace(False)
    t.step("x"); t.show("a", 1); t.items("b", [1]); t.text("c")
    assert capsys.readouterr().out == ""
    Trace(True).step("étape")
    assert "[1] étape" in capsys.readouterr().out
