"""llm_client.py — le seul point de contact avec Ollama (hors leçon).

Bibliothèque standard uniquement (urllib), comme l'exemple du cours.

- health()  : Ollama répond-il ? le modèle est-il installé ? chargé ? quelle part en VRAM ?
- chat()    : envoie les messages, reçoit la réponse en streaming, mesure chaque phase.
- Égress (FR-07, S9) : toute URL qui n'est pas locale est refusée.

Pourquoi le streaming ? Sans lui, une requête bloquée et une requête lente se ressemblent :
on attend, sans rien voir. En streaming on sait exactement où ça bloque :
  - avant le premier token  -> chargement du modèle, file d'attente, mémoire GPU ;
  - entre deux tokens        -> génération figée (blocage côté serveur).
"""
import json
import re
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from src import config

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(RuntimeError):
    """Toute erreur côté LLM, avec un message lisible pour l'utilisateur."""


# ---------------------------------------------------------------- égress
def check_local(url):
    """FR-07 : le texte des notes ne doit jamais quitter la machine."""
    host = urlparse(url).hostname
    if host not in LOCAL_HOSTS:
        raise LLMError(f"URL Ollama refusée (non locale) : {url}. FR-07 interdit l'envoi hors de la machine.")
    return url


# ---------------------------------------------------------------- HTTP
def _request(path, payload=None, timeout=10):
    url = check_local(config.OLLAMA_URL) + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama a répondu {e.code} sur {path} : {e.read().decode(errors='replace')}") from e
    except (urllib.error.URLError, ConnectionError, socket.timeout) as e:
        raise LLMError(f"Ollama injoignable sur {config.OLLAMA_URL} ({e}). "
                       "Le conteneur est-il lancé ? (docker ps)") from e


def _get_json(path, payload=None, timeout=10):
    with _request(path, payload, timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- santé
def health(model=None):
    """État du serveur et du modèle, sans rien générer."""
    model = model or config.LLM_MODEL
    info = {"url": config.OLLAMA_URL, "model": model}
    info["version"] = _get_json("/api/version")["version"]
    installed = {m["name"]: m for m in _get_json("/api/tags")["models"]}
    info["installed"] = model in installed
    if info["installed"]:
        d = installed[model].get("details", {})
        info["size_mb"] = round(installed[model]["size"] / 2**20)
        info["params"] = d.get("parameter_size")
        info["quantization"] = d.get("quantization_level")
    info["loaded"] = None
    for m in _get_json("/api/ps")["models"]:
        if m["name"] == model:
            info["loaded"] = _placement(m)
    return info


def _placement(ps_entry):
    """Part du modèle en VRAM. 100 % = tout sur GPU ; moins = découpé GPU/CPU (lent)."""
    size, vram = ps_entry.get("size", 0), ps_entry.get("size_vram", 0)
    return {
        "size_mb": round(size / 2**20),
        "vram_mb": round(vram / 2**20),
        "gpu_pct": round(100 * vram / size) if size else 0,
        "context": ps_entry.get("context_length"),
        "expires_at": ps_entry.get("expires_at"),
    }


def loaded_placement(model=None):
    model = model or config.LLM_MODEL
    for m in _get_json("/api/ps")["models"]:
        if m["name"] == model:
            return _placement(m)
    return None


# ---------------------------------------------------------------- génération
def strip_think(text):
    """Retire les balises <think>…</think> que qwen3 peut produire même avec think=false."""
    return THINK_RE.sub("", text).strip()


def chat(messages, model=None, think=None, options=None, on_token=None,
         first_token_timeout=None, stall_timeout=None):
    """Envoie une conversation à Ollama et renvoie la réponse et ses mesures.

    on_token(kind, text) est appelé à chaque morceau reçu (kind = "thinking" ou "content") :
    c'est ce qui permet à --debug d'afficher les tokens au fil de l'eau.
    """
    model = model or config.LLM_MODEL
    think = config.LLM_THINK if think is None else think
    first_token_timeout = first_token_timeout or config.LLM_FIRST_TOKEN_TIMEOUT
    stall_timeout = stall_timeout or config.LLM_STALL_TIMEOUT
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": think,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": {**config.LLM_OPTIONS, **(options or {})},
    }

    t0 = time.perf_counter()
    first = None
    content, thinking, final = [], [], {}
    # Le délai de la socket s'applique à CHAQUE lecture : d'abord l'attente du premier token,
    # ensuite l'attente entre deux tokens.
    resp = _request("/api/chat", payload, timeout=first_token_timeout)
    with resp:
        while True:
            try:
                line = resp.readline()
            except (socket.timeout, TimeoutError) as e:
                phase = "le premier token" if first is None else "le token suivant"
                limit = first_token_timeout if first is None else stall_timeout
                raise LLMError(f"Aucune réponse d'Ollama pendant {limit:.0f} s en attendant {phase} "
                               f"(reçu jusqu'ici : {len(content) + len(thinking)} morceaux). "
                               "Blocage côté serveur.") from e
            if not line:
                break
            chunk = json.loads(line)
            if "error" in chunk:
                raise LLMError(f"Erreur Ollama : {chunk['error']}")
            msg = chunk.get("message", {})
            for kind, store in (("thinking", thinking), ("content", content)):
                piece = msg.get(kind)
                if piece:
                    if first is None:
                        first = time.perf_counter() - t0
                        _set_read_timeout(resp, stall_timeout)
                    store.append(piece)
                    if on_token:
                        on_token(kind, piece)
            if chunk.get("done"):
                final = chunk
                break

    wall = time.perf_counter() - t0
    raw = "".join(content)
    return {
        "text": strip_think(raw),
        "raw": raw,
        "thinking": "".join(thinking),
        "done_reason": final.get("done_reason"),
        "stats": _stats(final, wall, first),
    }


def _set_read_timeout(resp, seconds):
    """Après le premier token, on passe au délai « entre deux tokens » (plus court).
    Si la socket n'est pas accessible, on garde simplement le délai initial."""
    try:
        resp.fp.raw._sock.settimeout(seconds)
    except AttributeError:
        pass


def _stats(final, wall, first):
    ns = 1e9
    s = {
        "wall_s": round(wall, 2),
        "first_token_s": round(first, 2) if first is not None else None,
        "load_s": round(final.get("load_duration", 0) / ns, 2),
        "prompt_tokens": final.get("prompt_eval_count", 0),
        "prompt_s": round(final.get("prompt_eval_duration", 0) / ns, 2),
        "output_tokens": final.get("eval_count", 0),
        "output_s": round(final.get("eval_duration", 0) / ns, 2),
    }
    s["tokens_per_s"] = round(s["output_tokens"] / s["output_s"], 1) if s["output_s"] else None
    return s
