"""config.py — les réglages partagés par tous les modules (hors leçon).

Un seul endroit pour les chemins, le LLM et les rôles : changer de modèle ou d'URL se fait ici,
sans toucher aux modules de session. Les variables d'environnement permettent de surcharger
sans modifier le code (ex. OLLAMA_MODEL=qwen3:0.6b python main.py ...).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- chemins
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"                  # notes non structurées  -> VDB (S4)
STRUCTURED = DATA / "structured"    # CSV                    -> KG  (S3)
INBOX = DATA / "inbox"              # notes en attente       -> porte d'ingestion (S9)
EVAL = DATA / "eval"                # gold sets              -> S7, S8
STORAGE = ROOT / "storage"          # généré par --ingest (graphe, index) ; non versionné

# ---------------------------------------------------------------- LLM (Ollama, local uniquement : FR-07)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
LLM_THINK = False                   # qwen3 "réfléchit" par défaut : plus lent, et des <think> dans la réponse
LLM_KEEP_ALIVE = "10m"              # garder le modèle chargé entre deux questions
LLM_OPTIONS = {
    "temperature": 0,               # réponses reproductibles (test de régression, S7)
    "seed": 42,
    "num_ctx": 4096,                # règles + 3 chunks + question (S5)
    "num_predict": 512,             # borne la longueur : une réponse courte, jamais une boucle infinie
}
# Deux délais différents : un modèle peut mettre du temps à se charger (premier token),
# mais une fois lancé, un silence prolongé entre deux tokens signale un blocage.
LLM_FIRST_TOKEN_TIMEOUT = float(os.environ.get("LLM_FIRST_TOKEN_TIMEOUT", 120))   # secondes
LLM_STALL_TIMEOUT = float(os.environ.get("LLM_STALL_TIMEOUT", 30))                # secondes entre deux tokens

# ---------------------------------------------------------------- rôles (S9)
ROLES = {
    "guest":   {"all"},
    "student": {"all", "student"},
    "staff":   {"all", "student", "staff"},
}
DEFAULT_ROLE = "guest"

# ---------------------------------------------------------------- réponses
ABSTAIN = "Je ne sais pas - cette information n'est pas dans mes sources."
