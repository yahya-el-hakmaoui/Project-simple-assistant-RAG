import pytest

from src import config
from src import llm_client as llm


def test_non_local_url_is_refused():
    with pytest.raises(llm.LLMError, match="non locale"):
        llm.check_local("https://api.example.com")
    assert llm.check_local("http://localhost:11434")
    assert llm.check_local("http://127.0.0.1:11434")


def test_strip_think():
    assert llm.strip_think("<think>je réfléchis</think>\nRéponse.") == "Réponse."


def test_unreachable_server_gives_clear_error(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://localhost:1")
    with pytest.raises(llm.LLMError, match="injoignable"):
        llm.health()


@pytest.mark.llm
def test_health_reports_model():
    h = llm.health()
    assert h["installed"] and h["version"]


@pytest.mark.llm
def test_chat_streams_and_measures():
    seen = []
    out = llm.chat([{"role": "user", "content": "Réponds seulement : OK"}], on_token=lambda k, t: seen.append(t),
                   options={"num_predict": 10})
    assert out["text"] and seen and out["stats"]["output_tokens"] > 0
    assert out["thinking"] == ""                              # think=False par défaut
