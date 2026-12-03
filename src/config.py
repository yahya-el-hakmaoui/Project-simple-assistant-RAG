"""config.py — les réglages partagés par tous les modules (hors leçon).

Un seul endroit pour les chemins, les modèles, les seuils et les rôles : changer de modèle ou d'URL
se fait ici, sans toucher aux modules de session. Les variables d'environnement permettent de
surcharger sans modifier le code (ex. OLLAMA_MODEL=qwen3:0.6b python main.py ...).
"""
import os
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------- chemins
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"                  # notes non structurées  -> VDB (S4)
STRUCTURED = DATA / "structured"    # CSV                    -> KG  (S3)
INBOX = DATA / "inbox"              # notes en attente       -> porte d'ingestion (S9)
EVAL = DATA / "eval"                # gold sets              -> S7, S8
STORAGE = Path(os.environ.get("AIAC_STORAGE", ROOT / "storage"))   # généré par --ingest ; non versionné
KG_FILE = "kg.json"
REPORT_FILE = "ingest_report.json"
CHROMA_DIR = "chroma"

# ---------------------------------------------------------------- date de référence (FR-02)
# La fraîcheur dépend de la date : --today (ou AIAC_TODAY) permet de rejouer le contrôle.
_TODAY = os.environ.get("AIAC_TODAY")


def today():
    return date.fromisoformat(_TODAY) if _TODAY else date.today()


def set_today(value):
    global _TODAY
    _TODAY = value


MAX_AGE_DAYS = 365                  # FR-02 : une note non révisée depuis un an est purgée

# ---------------------------------------------------------------- recherche (S4, S5)
EMBED_MODEL = "intfloat/multilingual-e5-small"            # multilingue : le corpus est en français
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER = os.environ.get("AIAC_RERANKER", "cross-encoder")   # "cross-encoder" ou "lexical" (repli)
CHUNK_MAX_WORDS = 40                # stratégie C (fenêtre) : budget de mots par chunk
CHUNK_OVERLAP = 8                   # chevauchement en mots entre deux chunks
K_RETRIEVE = 10                     # candidats par récupérateur (dense, BM25)
K_CONTEXT = 3                       # chunks collés dans le prompt
RRF_K = 60                          # constante de Reciprocal Rank Fusion

# ---------------------------------------------------------------- abstention (S6)
FLOOR = 0.25                        # seuil sur le score du reranker ; choisi par try_floors() (S6) : bande ] 0.213 ; 0.291 ]
ABSTAIN = "Je ne sais pas - cette information n'est pas dans mes sources."
VERIFY = os.environ.get("AIAC_VERIFY", "1") == "1"   # vérification oui/non par le LLM avant la rédaction (S6)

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

# ---------------------------------------------------------------- accès (S9)
ROLES = {
    "guest":   {"all"},
    "student": {"all", "student"},
    "staff":   {"all", "student", "staff"},
}
DEFAULT_ROLE = "guest"
ALLOWED_DOMAIN = "aiac.example"     # porte d'ingestion : e-mails et URL hors de ce domaine = suspects
