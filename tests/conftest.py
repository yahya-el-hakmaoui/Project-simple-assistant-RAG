"""Configuration des tests : un stockage temporaire et une date fixe, pour des résultats reproductibles.

    pytest                  # tous les tests (ceux marqués llm sont sautés si Ollama ne répond pas)
    pytest -m "not llm"     # sans le LLM (rapide)
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

# AVANT tout import de src : config lit ces variables au chargement.
os.environ["AIAC_STORAGE"] = tempfile.mkdtemp(prefix="aiac-tests-")
atexit.register(shutil.rmtree, os.environ["AIAC_STORAGE"], ignore_errors=True)   # nettoyé en fin de session
os.environ["AIAC_TODAY"] = "2026-12-03"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: appelle le LLM (Ollama doit tourner)")


def _ollama_up():
    from src import llm_client
    try:
        return llm_client.health()["installed"]
    except llm_client.LLMError:
        return False


def pytest_collection_modifyitems(config, items):
    if any("llm" in item.keywords for item in items) and not _ollama_up():
        skip = pytest.mark.skip(reason="Ollama injoignable ou modèle absent")
        for item in items:
            if "llm" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def ingested():
    """Une ingestion complète (porte + graphe + index par rôle), une seule fois pour toute la session."""
    from src import S9_access_control as acc
    return acc.ingest()


@pytest.fixture
def no_llm(monkeypatch):
    """Prouve qu'une étape n'appelle PAS le LLM : tout appel échoue."""
    from src import llm_client

    def boom(*a, **k):
        raise AssertionError("le LLM a été appelé")
    monkeypatch.setattr(llm_client, "chat", boom)
