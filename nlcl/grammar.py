"""Grammar-graph fallback: a vocabulary of words plus a graph of grammar rules.

The idea (from the project author): instead of one hand-written pattern per
phrasing, keep a *set of words* (each tagged with the word class it belongs
to) and *parse by walking the graph of grammar rules* over those classes.  A
sentence whose exact wording was never seen - but whose words are known and
whose class-path through the graph is valid - is then mapped to the canonical
phrasing the pattern frames already understand, instead of being mis-parsed
or guessed at.

This module never runs FIRST.  It runs after the pattern frames, and only
when their reading is doubtful:

  * a clause raised an error, or produced no ops, or
  * a SET op carries keys that are not real properties but grammar-class
    words glued together ("wants", "health_wants", "known", "boost_health_by")
    - the classic silent mis-parse family (`wants: "be fast"`,
    `health < 1` turning into `health_falls < 1`).

Because the fallback is conditional, everything the pattern layer parses
correctly today is untouched; because the rules are over word CLASSES, any
wording built from the same classes works (not just the sentences that
motivated the rule).  New vocabulary enters through the existing lexicon
TSVs / `learn_word` - the graph itself stays fixed, which is what keeps the
layer from over-fitting to particular sentences.

Discipline: the rules were written against bench/GRAMMAR_HOLDOUT.md (fixed
before implementation, none of its sentences are in the benchmark corpus)
and the locked test split was not consulted.
"""
from __future__ import annotations

import re

ENABLED = True        # tests switch this off to reproduce the pattern-only behaviour

# --------------------------------------------------------------------- word classes
# Function-word classes.  These are the graph's closed classes: they are
# grammar glue, not vocabulary, so they live here.  Content words (kinds,
# properties, adjectives, entity names) come from the modules / lexicon /
# state and are checked at rewrite time.
MODAL = {"wants", "want", "needs", "need", "must", "ought", "gotta"}
BE = {"be", "become", "becomes", "get", "gets", "stay", "stays", "remain",
      "remains", "feel", "feels", "seem", "seems", "look", "looks",
      "appear", "appears", "equal", "equals", "reach", "reaches"}
NAMING = {"dub", "dubbed", "entitle", "entitled", "christen", "christened",
          "nickname", "known"}                                   # "X is known as Y"
INCREASE = {"boost", "bump", "hike", "jack"}                      # + "up"
DECREASE = {"cut", "trim", "slash", "shave"}
MOTION = {"fall", "falls", "fell", "dip", "dips", "dipped", "drop", "drops",
          "dropped", "sink", "sinks", "sank", "descend", "descends",
          "descended", "plummet", "plummets", "plunge", "plunges", "plunged",
          "go", "goes", "went", "rise", "rises", "rose", "climb", "climbs",
          "climbed", "jump", "jumps", "jumped", "grow", "grows", "grew",
          "exceed", "exceeds", "exceeded", "pass", "passes", "passed",
          "slide", "slides", "slid"}
COMPARATORS = {"below", "under", "above", "over"}                 # conditions only
SHELL_CREATE = {"produce", "generate", "form", "establish", "build"}

# hedges mirror fuzzy.py's HEDGE_WORDS / AMOUNT_WORDS plus the small-amount
# family the pattern layer's phrasing rules hard-code (a tad, a touch, ...)
_HEDGE = (r"(?:very|really|super|extremely|incredibly|quite|pretty|fairly|"
          r"somewhat|rather|slightly|kind\s+of|sort\s+of|much|way|far|"
          r"a\s+(?:bit|little|tad|touch|smidge|smidgen|wee\s+bit|tiny\s+bit|lot|bunch))")
_MODAL_RE = r"(?:wants?|needs?|must|ought\s+to|gotta|has\s+to|have\s+to)"
_BE_RE = (r"(?:be|become(?:s)?|get(?:s)?|stay(?:s)?|remain(?:s)?|feel(?:s)?|"
          r"seem(?:s)?|look(?:s)?|appear(?:s)?|equal(?:s)?|reach(?:es)?)")
_MOTION_RE = "|".join(sorted(MOTION, key=len, reverse=True))


def _cls(words: set[str]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


# --------------------------------------------------------------------- helpers
def _is_entity(phrase: str, state) -> bool:
    """The phrase names an existing entity (or is it/this/that)."""
    from .ir import ident, singular
    p = phrase.strip().lower()
    if not p or p in ("it", "this", "that", "them"):
        return p in ("it", "this", "that", "them")
    p = re.sub(r"^(?:the|a|an)\s+", "", p)
    if state is None:
        return False
    for e in state.entities.values():
        if p in (e.id, e.name.lower(), e.kind.lower()) or ident(p) == e.name.lower() \
                or singular(p) == e.kind.lower():
            return True
    return False


def _is_adjective(word: str) -> bool:
    """A fuzzy adjective or comparative the KB actually knows ('fast', 'brighter')."""
    from . import fuzzy
    try:
        return bool(fuzzy.adjective(word) or fuzzy.comparative(word))
    except Exception:                                            # noqa: BLE001
        return False


def wordish_key(key: str) -> bool:
    """True when a SET key is grammar-class glue, not a property.

    'wants', 'health_wants', 'known', 'boost_health_by' - the silent
    mis-parse family.  The check is on word classes, never on whole
    sentences, so it cannot memorise particular inputs.
    """
    classes = MODAL | NAMING | INCREASE | DECREASE
    parts = {p for p in re.split(r"[^a-z]+", key.lower()) if p}
    parts.add(key.lower().strip("_"))
    parts |= {p.rstrip("s") for p in parts if p}                  # want / need / boost...
    return bool(parts & classes)


# --------------------------------------------------------------------- condition path
_COND_MOTION = re.compile(
    rf"\b([a-z_][\w.]*)\s+(?:{_MOTION_RE})\s+(below|under|above|over)(?=\s+(?:-?[\d.]+|zero\b|the\b))")


def cond_motion(s: str) -> str:
    """'health falls under 2' -> 'health under 2'.

    A motion verb between a property and a comparator is grammar glue: the
    comparison is about the property, not about a made-up compound property
    ('health_falls').  This generalises the pattern layer's fixed
    'drops|falls|goes + below' list to every verb of the MOTION class with
    every comparator.
    """
    if not ENABLED or not re.search(r"\b(?:below|under|above|over)\b", s):
        return s
    return _COND_MOTION.sub(r"\1 \2", s)


# --------------------------------------------------------------------- clause path
def rewrite(clause: str, state) -> str | None:
    """A doubtful clause -> the canonical phrasing the frames understand.

    Rules are tried class-first; every rule guards its slots (existing
    entity, known adjective, <= 3 property words) so that an unrecognised
    shape returns None and the original reading stands.
    """
    if not ENABLED:
        return None
    t = clause.strip().rstrip(".!?").strip()
    if not t or len(t.split()) > 12:
        return None
    for rule in (_r_modal_adj, _r_possessive_modal, _r_of_modal, _r_attr_modal,
                 _r_dub, _r_known_as, _r_arithmetic):
        canon = rule(t, state)
        if canon:
            return canon
    return None


def _r_modal_adj(t: str, state) -> str | None:
    # "knight wants to be fast" / "the lamp wants to be a bit brighter" -> "make ..."
    m = re.fullmatch(rf"(?P<t>(?:the\s+)?[\w' ]+?)\s+{_MODAL_RE}\s+(?:to\s+)?{_BE_RE}"
                     rf"(?:\s+(?P<h>{_HEDGE}))?\s+(?P<a>[a-z]+)", t, re.I)
    if not m:
        return None
    target, hedge, adj = m.group("t").strip(), m.group("h") or "", m.group("a").lower()
    if not _is_entity(target, state) or not _is_adjective(adj):
        return None
    return " ".join(["make", target] + ([hedge.strip()] if hedge.strip() else []) + [adj])


def _r_possessive_modal(t: str, state) -> str | None:
    # "knight's health wants to be 5" -> "knight's health should be 5"
    m = re.fullmatch(rf"(?:the\s+)?(?P<t>\w+)'s\s+(?P<p>[\w ]{{1,40}}?)\s+{_MODAL_RE}\s+"
                     rf"(?:to\s+)?{_BE_RE}\s+(?P<v>.+)", t, re.I)
    if not m:
        return None
    who, prop, val = m.group("t"), m.group("p").strip(), m.group("v").strip()
    if not _is_entity(who, state) or len(prop.split()) > 3:
        return None
    return f"{who}'s {prop} should be {val}"


def _r_of_modal(t: str, state) -> str | None:
    # "the speed of knight needs to be 6" -> "the speed of knight should be 6"
    m = re.fullmatch(rf"(?:the\s+)?(?P<p>[\w ]{{1,40}}?)\s+of\s+(?:the\s+)?(?P<t>\w+)\s+{_MODAL_RE}\s+"
                     rf"(?:to\s+)?{_BE_RE}\s+(?P<v>.+)", t, re.I)
    if not m:
        return None
    prop, who, val = m.group("p").strip(), m.group("t"), m.group("v").strip()
    if not _is_entity(who, state) or not prop or len(prop.split()) > 3:
        return None
    return f"the {prop} of {who} should be {val}"


def _r_attr_modal(t: str, state) -> str | None:
    # "the button text needs to become 'Go'" -> "set the button text to 'Go'"
    m = re.fullmatch(rf"(?:the\s+)?(?P<p>[\w' ]+?)\s+{_MODAL_RE}\s+(?:to\s+)?{_BE_RE}\s+(?P<v>.+)", t, re.I)
    if not m:
        return None
    prop, val = m.group("p").strip(), m.group("v").strip()
    words = prop.split()
    if not words or not _is_entity(" ".join(words[:1]), state) or len(words) > 3:
        return None
    return f"set the {prop} to {val}"


def _r_dub(t: str, state) -> str | None:
    m = re.fullmatch(rf"(?:{_cls(NAMING)})\s+(?:it|this|that|(?P<t>[\w' ]+?))(?:\s+as)?\s+(?P<n>\w+)", t, re.I)
    if not m:
        return None
    target = (m.group("t") or "it").strip()
    if not _is_entity(target, state):
        return None
    target = re.sub(r"^(?:the|a|an)\s+", "", target.lower())
    return f"rename {target} to {m.group('n')}"


def _r_known_as(t: str, state) -> str | None:
    m = re.fullmatch(r"(?P<t>[\w' ]+?)\s+(?:is|are)\s+known\s+as\s+(?P<n>\w+)", t, re.I) \
        or re.fullmatch(r"(?P<t>[\w' ]+?)\s+goes\s+by\s+the\s+name\s+(?:of\s+)?(?P<n>\w+)", t, re.I)
    if not m:
        return None
    target = m.group("t").strip()
    if not _is_entity(target, state):
        return None
    return f"rename {target} to {m.group('n')}"


def _r_arithmetic(t: str, state) -> str | None:
    # "boost knight health by 5" -> "increase knight health by 5"
    m = re.fullmatch(rf"(?:{_cls(INCREASE)}(?:\s+up)?|{_cls(DECREASE)}(?:\s+down)?)\s+(?:the\s+)?"
                     rf"(?:(?P<o>\w+)'s\s+)?(?P<p>[\w ]{{1,40}}?)(?:\s+by\s+(?P<n>-?[\d.]+))?", t, re.I)
    if not m:
        return None
    verb = t.split()[0].lower()
    up = verb in INCREASE
    who = f"{m.group('o')}'s " if m.group("o") else ""
    return f"{'increase' if up else 'decrease'} {who}{m.group('p').strip()} by {m.group('n') or 1}"


# --------------------------------------------------------------------- action path
def action(t: str) -> str | None:
    """'slow it down' / 'speed the fan up' -> 'make it slower' / 'make the fan faster'."""
    if not ENABLED:
        return None
    m = re.fullmatch(r"(?P<v>slow|speed)(?:\s+(?:down|up))?\s+(?:the\s+)?(?P<t>it|them|[\w]+)"
                     r"(?:\s+(?:down|up))?", t.strip(), re.I)
    if not m:
        return None
    verb = m.group("v").lower()
    comp = "slower" if verb == "slow" else "faster"
    return f"make {m.group('t')} {comp}"


def modal_value(v) -> bool:
    """A SET *value* that is modal glue ("needs to reach 9") rather than a value."""
    return isinstance(v, str) and bool(re.fullmatch(rf"{_MODAL_RE}\s.*", v.strip(), re.I))


# --------------------------------------------------------------------- shell path
def shell(t: str) -> str | None:
    """'produce a folder called logs' -> 'make a folder called logs'.

    A novel creation verb in front of a folder/file noun is read as the
    shell's make/create verb; the rest of the sentence goes through the
    existing shell frames unchanged.
    """
    if not ENABLED:
        return None
    m = re.fullmatch(rf"(?:{_cls(SHELL_CREATE)})\b(?P<rest>\s+.+)", t.strip(), re.I)
    if not m:
        return None
    rest = m.group("rest").strip()
    if not re.match(r"^(?:an?\s+|the\s+|new\s+|empty\s+|a\s+new\s+)*(?:text\s+)?"
                    r"(?:folder|directory|dir|file)\b", rest, re.I):
        return None
    return f"make {rest}"


# --------------------------------------------------------------------- learning gate
def canonical_word(word: str) -> bool:
    """A word the grammar can accept as a LEARNED target: it must name a real
    grammar-class or vocabulary member (a canonical kind, property, verb,
    adjective...).  The autopilot's induced rules are filtered through this:
    learning may extend the vocabulary inside the graph's classes, never
    paste sentence fragments over the grammar.
    """
    from . import fuzzy
    from .lexicon import load
    w = word.lower().strip()
    if not re.fullmatch(r"[a-z_][\w ]*", w) or len(w.split()) > 2:
        return False
    if w in MODAL or w in BE or w in NAMING or w in INCREASE or w in DECREASE \
            or w in SHELL_CREATE or w in COMPARATORS or w in MOTION:
        return True
    try:
        if fuzzy.adjective(w) or fuzzy.comparative(w):
            return True
    except Exception:                                            # noqa: BLE001
        pass
    targets = {" ".join(b) for _, b, _ in load()}
    if w in targets:
        return True
    from . import modules as modreg
    for m in modreg.load_modules().values():
        if w in {k.lower() for k in m.kinds} or w in {p.lower() for p in m.suggested_props}:
            return True
    from .weights import COMMON_PROPS
    return w in {p.lower() for p in COMMON_PROPS}


def constrain(rules: list) -> tuple[list, list]:
    """Split candidate rewrite rules into (grammar-consistent, refused).

    A rule (from, to) is consistent when `to` is a canonical word - the rule
    then just teaches a new word for something the grammar already knows.
    Rules whose target is a phrase or a non-class word are refused: those are
    sentence-shaped patches, the exact over-fitting path this layer closes.
    """
    ok, refused = [], []
    for a, b in rules:
        tgt = " ".join(b).lower().strip()
        if canonical_word(tgt):
            ok.append((a, b))
        else:
            refused.append((a, b))
    return ok, refused
