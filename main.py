"""main.py — point d'entrée CLI de l'assistant AIAC (RAG hybride : graphe + vecteurs, LLM local).

    python main.py --ingest                                    # construire le graphe et les index (une fois)
    python main.py --ask "Quel est le mot de passe WiFi des visiteurs ?"
    python main.py --ask "Quelle note faut-il pour valider un module ?" --role student --debug
    python main.py --interactive [--role staff]               # plusieurs questions, modèles chargés une fois
    python main.py --eval [--gold FICHIER] [--save F] [--compare F] [--role staff]
    python main.py --capstone [--today AAAA-MM-JJ]

Le pipeline : rôle (S9) -> routage notes / graphe (S8) -> recherche hybride, FLOOR, vérification (S5, S6)
-> le LLM (qwen3:1.7b sur Ollama) rédige -> contrôle des citations et de la fidélité (S6) -> réponse citée.
"""
import argparse
import shutil
import sys
import textwrap
import time

from src import config
from src import llm_client as llm
from src.utils import Trace, color_citations, set_color, style

EVAL_DEFAULT_ROLE = "staff"     # KPI-01 se mesure avec le rôle qui voit toutes les notes


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Assistant AIAC : RAG hybride (graphe + vecteurs) avec un LLM local (Ollama).",
        epilog="Exemple : python main.py --ask \"Qui enseigne Aérodynamique et où est son bureau ?\" --debug")
    p.add_argument("--ask", metavar="QUESTION", help="la question posée à l'assistant")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="poser plusieurs questions : les modèles ne sont chargés qu'une fois")
    p.add_argument("--role", choices=sorted(config.ROLES),
                   help=f"rôle de l'utilisateur, sans mot de passe (défaut : {config.DEFAULT_ROLE} ; "
                        f"{EVAL_DEFAULT_ROLE} pour --eval)")
    p.add_argument("--ingest", action="store_true", help="relancer l'ingestion (graphe + index par rôle)")
    p.add_argument("--debug", action="store_true", help="afficher chaque étape du pipeline")
    g = p.add_argument_group("évaluation")
    g.add_argument("--eval", action="store_true", help="évaluer l'assistant sur un gold set (S7)")
    g.add_argument("--gold", default=str(config.EVAL / "gold_extended.jsonl"), help="gold set utilisé par --eval")
    g.add_argument("--save", metavar="FICHIER", help="sauvegarder les résultats de --eval (base de régression)")
    g.add_argument("--compare", metavar="FICHIER", help="comparer --eval à une base : FIXED / BROKEN")
    g.add_argument("--capstone", action="store_true", help="vérifier chaque ligne du contrat (S10)")
    g.add_argument("--today", metavar="AAAA-MM-JJ", help="date de référence du contrôle de fraîcheur (FR-02)")
    p.add_argument("--no-color", action="store_true", help="désactiver les couleurs")
    a = p.parse_args(argv)
    if not (a.ask or a.ingest or a.eval or a.capstone or a.interactive):
        p.print_help()
        sys.exit(0)
    return a


# ---------------------------------------------------------------- mise en forme
def width():
    return min(shutil.get_terminal_size((100, 20)).columns, 100)


def rule(title="", color="cyan"):
    line = "─" * max(0, width() - len(title) - 4)
    print("\n" + style(f"── {title} " if title else "──", "bold", color) + style(line, color))


def wrap(text, indent="  "):
    """Coupe le texte à la largeur du terminal AVANT de le colorer (les codes ANSI faussent les largeurs)."""
    paragraphs = [textwrap.fill(p, width() - len(indent), initial_indent=indent, subsequent_indent=indent)
                  for p in text.splitlines() if p.strip()]
    return "\n".join(paragraphs)


def header(question, role):
    rule("Assistant AIAC")
    print(f"  {style('Question', 'grey')}  {style(question, 'bold')}")
    print(f"  {style('Rôle', 'grey')}      {style(role, 'magenta')}  {style('(notes : ' + ', '.join(sorted(config.ROLES[role])) + ')', 'grey')}")


def show_answer(res, seconds):
    if res["abstained"]:
        rule("Réponse", "yellow")
        print(style(wrap("⚠  " + res["text"]), "yellow"))
        print(f"\n  {style('motif', 'grey')}     {res.get('reason') or '-'}")
    else:
        rule("Réponse", "green")
        print(color_citations(wrap(res["text"])))
    details = []
    if res.get("route"):
        details.append(f"route {style(res['route'], 'bold')}")
    if res.get("score") is not None:
        details.append(f"score {res['score']}")
    if res.get("llm_calls") is not None:
        details.append(f"{res['llm_calls']} appel(s) LLM")
    details.append(f"{seconds:.1f} s")
    print(f"\n  {style('détails', 'grey')}   " + style(" · ", "grey").join(details))
    if res.get("sources") and not res["abstained"]:
        print(f"  {style('envoyées', 'grey')}  " + color_citations(", ".join(f"[{s}]" for s in res["sources"])))
    print()


def ok(msg):
    print(f"  {style('✓', 'green')} {msg}")


def warn(msg):
    print(f"  {style('!', 'yellow')} {msg}")


def fail(msg):
    print(f"\n{style('✗ Erreur', 'bold', 'red')} : {msg}\n", file=sys.stderr)


# ---------------------------------------------------------------- commandes
def cmd_ingest(debug):
    from src import S9_access_control as acc
    rule("Ingestion")
    t0 = time.perf_counter()
    r = acc.ingest(trace=Trace(debug))
    ok(f"graphe : {r['nodes']} nœuds, {r['edges']} arêtes, {len(r['notes_kept'])} notes")
    ok(f"index : {r['chunks']} chunks ({config.EMBED_MODEL})")
    for role, v in r["roles"].items():
        ok(f"rôle {style(f'{role:<8}', 'magenta')} {v['notes']} notes, {v['chunks']} chunks")
    for p in r["purged"]:
        warn(f"purgée (FR-02) : {p}")
    for d in r["duplicates"]:
        warn(f"doublon fusionné : {d}")
    for n in r["accepted"]:
        ok(f"inbox acceptée : {n}")
    for n, reasons in r["quarantined"].items():
        warn(f"inbox en {style('quarantaine', 'red')} : {n}")
        for reason in reasons:
            print(f"      {style('- ' + reason, 'grey')}")
    if r["orphans"]:
        warn(f"orphelins : {r['orphans']}")
    print(f"\n  {style(f'terminé en {time.perf_counter() - t0:.1f} s', 'grey')}")


def cmd_ask(question, role, debug):
    from src import S9_access_control as acc
    header(question, role)
    t0 = time.perf_counter()
    res = acc.secure_answer(question, role, Trace(debug))
    show_answer(res, time.perf_counter() - t0)


INTERACTIVE_HELP = """  Tapez une question, ou une commande :
    :role guest|student|staff   changer de rôle
    :debug                      activer / désactiver le mode debug
    :aide                       cette aide
    :q                          quitter"""


def cmd_interactive(role, debug):
    """Charger les modèles UNE fois (~25 s sur CPU), puis répondre en quelques secondes par question."""
    from src import S3_ingestion_kg as kg
    from src import S9_access_control as acc
    from src.S4_vector_index import embedder
    from src.S5_rag_chain import cross_encoder
    rule("Assistant AIAC · mode interactif")
    t0 = time.perf_counter()
    print(f"  {style('chargement des modèles (e5, cross-encoder) et du graphe…', 'grey')}", flush=True)
    embedder(), cross_encoder()
    graph = kg.load_graph()
    assistants = {}
    print(f"  {style(f'prêt en {time.perf_counter() - t0:.1f} s', 'grey')}\n")
    print(INTERACTIVE_HELP)
    while True:
        try:
            line = input("\n" + style(f"[{role}{' · debug' if debug else ''}] ", "bold", "magenta") + style("› ", "bold")).strip()
        except EOFError:
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", "exit", "quit"):
            break
        if line.startswith(":role"):
            new = line.split()[-1]
            if new in config.ROLES:
                role = new
                ok(f"rôle : {style(role, 'magenta')}")
            else:
                warn(f"rôle inconnu : {new} (choix : {', '.join(sorted(config.ROLES))})")
            continue
        if line == ":debug":
            debug = not debug
            ok(f"debug : {'activé' if debug else 'désactivé'}")
            continue
        if line.startswith(":"):
            print(INTERACTIVE_HELP)
            continue
        if role not in assistants:
            assistants[role] = acc.Assistant(role, graph)
        header(line, role)
        t1 = time.perf_counter()
        try:
            res = assistants[role].ask(line, Trace(debug))
        except llm.LLMError as e:
            fail(f"LLM : {e}")
            continue
        show_answer(res, time.perf_counter() - t1)


def cmd_eval(args):
    from src import S9_access_control as acc
    from src.S4_vector_index import load_gold
    from src.S7_evaluation import compare, report, save
    role = args.role or EVAL_DEFAULT_ROLE
    gold = load_gold(args.gold)
    rule(f"Évaluation · {len(gold)} questions · rôle {role}")
    (rows, m), = acc.evaluate_roles(gold, roles=[role], progress=True).values()
    report(rows, m, f"{args.gold.rsplit('/', 1)[-1]}, rôle {role}, FLOOR {config.FLOOR}")
    if args.compare:
        compare(rows, args.compare)
    if args.save:
        save(rows, args.save)
        ok(f"résultats sauvegardés dans {args.save}")


def cmd_capstone():
    from src import S10_capstone as cap
    rule("Capstone · scorecard du contrat")
    lines, _, _ = cap.scorecard()
    cap.print_scorecard(lines, config.today())


def main(argv=None):
    args = parse_args(argv)
    if args.no_color:
        set_color(False)
    if args.today:
        config.set_today(args.today)
    try:
        if args.ingest:
            cmd_ingest(args.debug)
        if args.ask:
            cmd_ask(args.ask, args.role or config.DEFAULT_ROLE, args.debug)
        if args.interactive:
            cmd_interactive(args.role or config.DEFAULT_ROLE, args.debug)
        if args.eval:
            cmd_eval(args)
        if args.capstone:
            cmd_capstone()
    except FileNotFoundError as e:
        fail(f"{e}")
        return 1
    except llm.LLMError as e:
        fail(f"LLM : {e}")
        return 1
    except KeyboardInterrupt:
        fail("interrompu")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
