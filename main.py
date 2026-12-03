"""main.py — point d'entrée CLI de l'assistant AIAC.

Version 1 : test du LLM seul (pas encore de RAG). Elle vérifie qu'Ollama répond,
et mesure où passe le temps, pour diagnostiquer les attentes sans réponse.

    python main.py --ask "Bonjour, qui es-tu ?"
    python main.py --ask "Bonjour, qui es-tu ?" --debug
    python main.py --ask "Bonjour, qui es-tu ?" --debug --think     # comme Open WebUI (réflexion activée)
"""
import argparse
import sys

from src import config
from src import llm_client as llm

SYSTEM_PROMPT = ("Tu es l'assistant de l'école d'ingénieurs AIAC. "
                 "Réponds en français, en une à trois phrases.")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Assistant AIAC : RAG hybride (graphe + vecteurs) avec un LLM local.")
    p.add_argument("--ask", metavar="QUESTION", help="la question posée à l'assistant")
    p.add_argument("--role", choices=sorted(config.ROLES), default=config.DEFAULT_ROLE,
                   help=f"rôle de l'utilisateur (défaut : {config.DEFAULT_ROLE})")
    p.add_argument("--ingest", action="store_true", help="relancer l'ingestion (graphe + index)")
    p.add_argument("--debug", action="store_true", help="afficher chaque étape du pipeline")
    # --- diagnostic du LLM (version 1)
    p.add_argument("--think", action="store_true", help="activer la réflexion de qwen3 (comme Open WebUI)")
    p.add_argument("--model", default=config.LLM_MODEL, help=f"modèle Ollama (défaut : {config.LLM_MODEL})")
    return p.parse_args(argv)


# ---------------------------------------------------------------- affichage du mode debug
def step(n, title):
    print(f"\n\033[1m[{n}] {title}\033[0m")


def show(label, value):
    print(f"    {label:<22}: {value}")


def stream_printer():
    """Affiche les tokens au fil de l'eau : la réflexion en gris, la réponse en clair."""
    state = {"kind": None}

    def on_token(kind, text):
        if kind != state["kind"]:
            print("\n    " + ("--- réflexion ---" if kind == "thinking" else "--- réponse ---"))
            state["kind"] = kind
        print(f"\033[90m{text}\033[0m" if kind == "thinking" else text, end="", flush=True)

    return on_token


# ---------------------------------------------------------------- pipeline (v1 : LLM seul)
def run(args):
    dbg = args.debug

    if dbg:
        step(1, "Configuration")
        show("question", args.ask)
        show("rôle", args.role)
        show("URL Ollama", config.OLLAMA_URL)
        show("modèle", args.model)
        show("réflexion (think)", args.think)
        show("options", config.LLM_OPTIONS)
        show("délais", f"premier token {config.LLM_FIRST_TOKEN_TIMEOUT:.0f} s, "
                       f"entre tokens {config.LLM_STALL_TIMEOUT:.0f} s")

    if args.ingest:
        print("[ingest] pas encore disponible dans la version 1 (arrive avec S3 et S4).")

    # -- santé : on vérifie avant d'envoyer quoi que ce soit
    h = llm.health(args.model)
    if not h["installed"]:
        raise llm.LLMError(f"Modèle {args.model} absent d'Ollama. Lancer : ollama pull {args.model}")
    if dbg:
        step(2, "Santé d'Ollama")
        show("version", h["version"])
        show("modèle installé", f"{h['params']}, {h['quantization']}, {h['size_mb']} Mo sur disque")
        show("déjà chargé ?", _placement_text(h["loaded"]) if h["loaded"] else "non (chargement au 1er appel)")

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": args.ask}]
    if dbg:
        step(3, "Messages envoyés au LLM")
        for m in messages:
            show(m["role"], m["content"])
        step(4, "Génération (streaming)")

    out = llm.chat(messages, model=args.model, think=args.think,
                   on_token=stream_printer() if dbg else None)

    if dbg:
        print()
        step(5, "Mesures")
        s = out["stats"]
        show("temps total", f"{s['wall_s']} s")
        show("1er token après", f"{s['first_token_s']} s")
        show("chargement modèle", f"{s['load_s']} s")
        show("lecture du prompt", f"{s['prompt_tokens']} tokens en {s['prompt_s']} s")
        show("génération", f"{s['output_tokens']} tokens en {s['output_s']} s ({s['tokens_per_s']} tokens/s)")
        show("fin", out["done_reason"])
        show("réflexion produite", f"{len(out['thinking'])} caractères")
        show("placement mémoire", _placement_text(llm.loaded_placement(args.model)))
        step(6, "Réponse finale")

    if out["text"]:
        print(out["text"])
    elif out["done_reason"] == "length" and out["thinking"]:
        print(f"(réponse vide : les {config.LLM_OPTIONS['num_predict']} tokens autorisés ont tous été "
              "consommés par la réflexion. Relancer sans --think.)")
    else:
        print("(réponse vide)")


def _placement_text(p):
    if not p:
        return "inconnu"
    where = "100 % GPU" if p["gpu_pct"] >= 100 else (
        "100 % CPU" if p["gpu_pct"] == 0 else f"{p['gpu_pct']} % GPU / {100 - p['gpu_pct']} % CPU (découpé)")
    return f"{p['size_mb']} Mo en mémoire dont {p['vram_mb']} Mo en VRAM -> {where}, contexte {p['context']}"


def main(argv=None):
    args = parse_args(argv)
    if not args.ask and not args.ingest:
        parse_args(["--help"])
    try:
        if args.ask:
            run(args)
        else:
            print("[ingest] pas encore disponible dans la version 1 (arrive avec S3 et S4).")
    except llm.LLMError as e:
        print(f"\nErreur LLM : {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
