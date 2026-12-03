"""utils.py — la boîte à outils partagée (hors leçon). L'équivalent de mini.py dans l'exemple du cours.

- key()        : la clé canonique d'un nom (casse, espaces, accents) : sans elle, les jointures échouent en silence.
- tokens()     : l'analyseur français partagé par TOUTES les étapes (tf, BM25, couverture, routeur).
- parse_note() : une note = des lignes d'en-tête « clé: valeur », une ligne vide, puis le corps.
- tf_vector(), cosine() : les vecteurs creux du cours (S4).
- Trace        : l'affichage du mode --debug, étape par étape.
"""
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import date

# Mots vides français (déjà sans accents, comme les tokens).
STOPWORDS = set("""
a au aux avec ce ces cet cette dans de des du elle elles en est et etre eux il ils je la le les leur leurs
lui ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes
toi ton tu un une vos votre vous y sont ont avez ai as avons etes etait faut peut peuvent doit doivent
quel quelle quels quelles est-ce ceci cela ca si plus tres tout tous toute toutes chaque comment quand
combien pourquoi apres avant entre sans sous aussi alors donc dont puis
""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[@./:\-][a-z0-9]+)*")


def strip_accents(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def key(name):
    """Clé canonique : « Scolarité », « Scolarite » et «  scolarité » donnent la même clé."""
    return re.sub(r"\s+", " ", strip_accents(str(name)).strip().lower())


def stem(word):
    """Racinisation volontairement grossière (comme dans le cours) : pluriel en -s / -x."""
    if len(word) > 3 and word[-1] in "sx" and not any(c.isdigit() for c in word):
        return word[:-1]
    return word


def tokens(text):
    """Analyseur français : minuscules, sans accents, sans mots vides, racinisé.
    Garde les codes entiers : aiac@2026, d-210, 12/20, 8:30."""
    words = TOKEN_RE.findall(strip_accents(text.lower()))
    return [stem(w) for w in words if w not in STOPWORDS and len(w) > 1]


# ---------------------------------------------------------------- notes
def parse_note(path):
    """Renvoie (méta, corps). L'en-tête s'arrête à la première ligne vide."""
    header, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    meta = {}
    for line in header.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    return meta, body.strip()


def note_record(path, origin="raw"):
    """Une note comme enregistrement : {id, text, topic, role, updated, author, path, origin}."""
    meta, body = parse_note(path)
    return {
        "id": path.stem,
        "text": body,
        "topic": key(meta.get("topic", "")),
        "role": key(meta.get("role", "")),
        "updated": meta.get("updated"),
        "author": meta.get("author"),
        "path": str(path),
        "origin": origin,
    }


def load_notes(directory, origin="raw"):
    return [note_record(p, origin) for p in sorted(directory.glob("*.md"))]


def age_days(updated, today):
    """Âge d'une note en jours ; None si la date manque ou est invalide."""
    try:
        return (today - date.fromisoformat(updated)).days
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- vecteurs creux
def tf_vector(text):
    return Counter(tokens(text))


def cosine(a, b):
    dot = sum(a[w] * b.get(w, 0) for w in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- couleurs du terminal (codes ANSI)
# Désactivées si la sortie n'est pas un terminal (redirection vers un fichier) ou si NO_COLOR est défini
# (convention https://no-color.org). FORCE_COLOR=1 les force.
COLOR = (sys.stdout.isatty() and "NO_COLOR" not in os.environ) or "FORCE_COLOR" in os.environ
CODES = {"bold": 1, "dim": 2, "italic": 3, "underline": 4, "red": 31, "green": 32, "yellow": 33,
         "blue": 34, "magenta": 35, "cyan": 36, "white": 37, "grey": 90}
SESSION_COLORS = {"S3": "blue", "S4": "magenta", "S5": "cyan", "S6": "yellow", "S7": "white",
                  "S8": "green", "S9": "red", "S10": "white"}
CITATION_RE = re.compile(r"\[(?:source|graph)\s*:[^\]]*\]")


def set_color(enabled):
    global COLOR
    COLOR = enabled


def style(text, *names):
    """style("ok", "bold", "green") -> texte coloré, ou texte brut si les couleurs sont désactivées."""
    if not COLOR or not names:
        return str(text)
    return "\033[" + ";".join(str(CODES[n]) for n in names) + "m" + str(text) + "\033[0m"


def color_citations(text):
    """Met les citations en évidence : [source: wifi#0], [graph: contacts.csv]."""
    return CITATION_RE.sub(lambda m: style(m.group(0), "cyan"), text)


# ---------------------------------------------------------------- mode --debug
class Trace:
    """Affiche chaque étape du pipeline quand --debug est actif ; ne fait rien sinon.
    Chaque session a sa couleur : on voit d'un coup d'œil quel module parle."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.n = 0

    def __bool__(self):
        return self.enabled

    def step(self, title):
        if self.enabled:
            self.n += 1
            color = SESSION_COLORS.get(title.split(" ", 1)[0], "white")
            print("\n" + style(f"[{self.n}]", "bold", color) + " " + style(title, "bold"))

    def show(self, label, value=""):
        if self.enabled:
            value = value if isinstance(value, str) else repr(value)
            print(f"    {style(f'{label:<22}', 'grey')} {color_citations(value)}")

    def items(self, label, values):
        if self.enabled:
            print(f"    {style(label, 'grey')}")
            for v in values:
                print(f"      {style('•', 'grey')} {color_citations(str(v))}")

    def text(self, value):
        if self.enabled:
            print(value, end="", flush=True)


QUIET = Trace(False)
