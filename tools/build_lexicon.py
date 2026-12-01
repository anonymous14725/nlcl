#!/usr/bin/env python3
"""Build the NLCL lexicon (nlcl/kb/lexicon/*.tsv).

Every row is a *meaning-bearing* rewrite  from -> to  that the parser applies before it reads a sentence
(the same RewriteTable used for synonyms), so "eliminate hero" is read as "delete hero".

Sources, in priority order (a curated row always beats a WordNet row):
  curated    hand-written seeds in this file
  wordnet    synonyms of a seed, accepted only if
               * the synonym is among the first senses of the seed (primary meaning),
               * the synonym's OWN first sense is that same synset (mutual agreement), and
               * the synonym maps to exactly one target (ambiguous words are dropped)
  inflection regular + irregular verb forms of every core verb
Words that already mean something to NLCL (core lexicon, module kinds / keywords / domain names,
common property names, function words) are never rewritten.

Usage:  python tools/build_lexicon.py             curated + inflections (default)
        python tools/build_lexicon.py --wordnet   also add WordNet rows (experimental: noisy, e.g.
                                                   rooter->fan, political program->platform)
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "nlcl" / "kb" / "lexicon"

from nlcl.tokens import ATOMIC                      # noqa: E402
from nlcl.weights import COMMON_PROPS               # noqa: E402
from nlcl import modules as modreg                  # noqa: E402

# ------------------------------------------------------------------------------------ curated seeds
# canonical verb the parser already understands -> extra surface verbs (single words or phrases)
VERBS = {
    "create": ["design", "construct", "fabricate", "produce", "instantiate", "set up", "bring up", "spin up", "put together",
               "whip up", "come up with", "establish", "initialize", "initialise", "provision", "mint", "craft",
               "introduce", "deploy", "stand up"],
    "delete": ["eliminate", "remove", "erase", "wipe", "wipe out", "get rid of", "throw away", "discard", "scrap",
               "dispose of", "take out", "take away", "purge", "terminate", "annihilate", "obliterate",
               "exterminate", "uninstall", "abolish", "banish", "ditch", "nuke",
               "clear out", "strip out"],
    "rename": ["retitle", "relabel", "rebrand", "re-name"],
    "move": ["relocate", "shift", "transfer", "teleport", "reposition", "push over"],
    "show": ["display", "print out", "reveal", "list out", "give me a list of", "tell me about",
             "what is in", "what's in", "inspect"],
    "run": ["kick off", "fire up"],
    "build": ["compile", "assemble", "generate code for", "export", "render out", "package"],
    "connect": ["link up", "hook up", "wire up"],
    "disconnect": ["unplug", "unhook", "sever", "cut off", "decouple", "break the link"],
    "undo": ["roll back", "rollback", "take back"],
    "copy": ["duplicate", "clone", "replicate", "cp"],
}

# canonical property -> aliases
PROPS = {
    "health": ["hp", "hit points", "hit point", "hitpoints", "life points", "vitality", "life force", "hit-points"],
    "speed": ["pace", "velocity of movement", "move speed", "movement speed", "walk speed", "run speed"],
    "color": ["colour"],
    "damage": ["attack power", "attack damage", "strength of attack", "dmg"],
    "score": ["points scored", "point total"],
    "lives": ["extra lives", "remaining lives", "life count"],
    "size": ["dimensions"],
    "temperature": [],
    "brightness": ["luminosity", "luminance", "light level"],
    "mass": ["weight"],
    "position": ["location", "coordinates", "whereabouts"],
    "name": ["title of", "label of"],
    "text": ["wording"],
    "interval_ms": ["interval"],
    "frequency": ["hz rate"],
    "voltage": ["volts"],
    "price": ["fee"],
    "stock": ["units in stock", "quantity on hand"],
}

# canonical module kind -> aliases a person might use for the same thing
KINDS = {
    "enemy": ["foe", "monster", "opponent", "adversary", "baddie", "bad guy", "villain",
              "foeman", "antagonist", "nemesis"],
    "player": ["hero", "protagonist", "avatar", "gamer", "playable character", "main character"],
    "coin": ["gold piece", "treasure"],
    "obstacle": ["barrier", "hurdle", "roadblock", "wall block", "hazard", "trap"],
    "platform": ["ledge", "floor tile", "ground tile", "stepping stone"],
    "bullet": ["projectile", "missile"],
    "pickup": ["collectible", "power-up", "powerup", "item drop", "loot"],
    "npc": ["non-player character", "townsperson", "villager", "bystander"],
    "button": ["push button", "pushbutton", "pushbutton switch"],
    "label": ["tag line"],
    "led": ["light emitting diode", "indicator light", "pilot light", "status light", "light-emitting diode"],
    "buzzer": ["beeper", "piezo", "sounder", "alarm speaker"],
    "fan": ["blower", "ventilator"],
    "motor": ["actuator drive", "dc motor", "engine drive"],
    "sensor": ["detector", "transducer"],
    "display": ["screen", "monitor screen", "readout", "panel display"],
    "robot": ["automaton", "droid", "android machine"],
    "vehicle": ["automobile", "motorcar"],
    "service": ["daemon", "microservice", "background process"],
    "server": ["backend"],
    "dashboard": ["control panel", "status board", "overview page"],
    "counter": ["tally counter", "incrementer", "accumulator"],
    "timer": ["stopwatch", "countdown", "clock timer"],
    "enclosure": ["casing", "cabinet", "project box"],
    "bracket": ["support arm", "angle bracket", "mounting arm"],
    "gear": ["cog", "cogwheel", "sprocket"],
    "cube": ["hexahedron", "dice block"],
    "cylinder": ["tube"],
    "state machine": ["automaton model", "finite automaton"],
    "camera": ["viewpoint"],
    "light": ["lamp light", "spotlight", "illumination"],
    "board": ["dev board", "development board", "devboard", "mcu board", "circuit board"],
    "esp32": ["esp 32", "esp-32", "esp32 board"],
    "app": ["application", "program window", "desktop program"],
    "slider": ["range control", "fader"],
    "checkbox": ["tick box", "check box", "tickbox"],
    "dropdown": ["drop-down", "combo box", "select box", "pulldown"],
}

# adjectives / comparatives are fuzzy meanings, kept in kb/core.pl (vague/3, comparative/3); here we only add
# the extra surface forms that mean the same as a fuzzy word already defined there.
ADJECTIVES = {
    "fast": ["speedy", "swift", "rapid", "quick", "brisk", "zippy", "fleet", "hasty", "nippy", "lightning fast"],
    "slow": ["sluggish", "leisurely", "unhurried", "plodding", "lethargic", "tardy", "crawling"],
    "bright": ["brilliant", "luminous", "radiant", "vivid", "glowing", "dazzling", "shining"],
    "dim": ["faint", "murky", "dusky", "subdued", "gloomy", "shadowy"],
    "big": ["large", "huge", "giant", "enormous", "massive", "gigantic", "vast", "immense", "hefty"],
    "small": ["tiny", "little", "miniature", "compact", "petite", "minute", "wee", "mini"],
    "hot": ["scorching", "boiling", "burning", "sweltering", "blazing", "toasty"],
    "cold": ["freezing", "chilly", "icy", "frosty", "frigid", "wintry"],
    "loud": ["noisy", "deafening", "thunderous", "booming", "blaring"],
    "quiet": ["silent", "hushed", "muted", "soft-spoken", "whispering"],
    "strong": ["powerful", "mighty", "robust", "sturdy", "tough", "potent"],
    "weak": ["feeble", "frail", "fragile", "puny", "flimsy", "faint-hearted"],
}

STOP = set("""a an the and or but if then else of in on at to for from by with without into onto over under up down out off
it its this that these those is are was were be been being am do does did done have has had having i me my we our you your
he she they them their his her not no nor so as than too very can could should would may might must will shall just
also only own same such more most less least much many some any each every all both few other another what which who
whom whose when where why how here there now once again about above across after against along among around before
behind below beside between beyond during except inside near outside past since through toward towards until upon
within yes ok okay please thanks thank hello hi""".split())


# ------------------------------------------------------------------------------------ helpers
def forms(verb: str) -> dict[str, str]:
    """Surface forms of a verb (first word is inflected, the rest of a phrase is kept)."""
    irregular = {
        "make": ("makes", "made", "made", "making"), "give": ("gives", "gave", "given", "giving"),
        "build": ("builds", "built", "built", "building"), "run": ("runs", "ran", "run", "running"),
        "set": ("sets", "set", "set", "setting"), "put": ("puts", "put", "put", "putting"),
        "undo": ("undoes", "undid", "undone", "undoing"), "show": ("shows", "showed", "shown", "showing"),
        "get": ("gets", "got", "gotten", "getting"), "take": ("takes", "took", "taken", "taking"),
        "hold": ("holds", "held", "held", "holding"), "keep": ("keeps", "kept", "kept", "keeping"),
        "bind": ("binds", "bound", "bound", "binding"), "drop": ("drops", "dropped", "dropped", "dropping"),
        "hook": ("hooks", "hooked", "hooked", "hooking"), "wire": ("wires", "wired", "wired", "wiring"),
        "go": ("goes", "went", "gone", "going"), "mean": ("means", "meant", "meant", "meaning"),
        "spin": ("spins", "spun", "spun", "spinning"), "cut": ("cuts", "cut", "cut", "cutting"),
        "throw": ("throws", "threw", "thrown", "throwing"),
        "wipe": ("wipes", "wiped", "wiped", "wiping"),
        "break": ("breaks", "broke", "broken", "breaking"), "stand": ("stands", "stood", "stood", "standing"),
        "come": ("comes", "came", "come", "coming"),
        "teach": ("teaches", "taught", "taught", "teaching"), "choose": ("chooses", "chose", "chosen", "choosing"),
        "write": ("writes", "wrote", "written", "writing"), "lay": ("lays", "laid", "laid", "laying"),
    }
    parts = verb.split(" ", 1)
    head, tail = parts[0], (" " + parts[1] if len(parts) > 1 else "")
    if head in irregular:
        s, p, pp, g = irregular[head]
    else:
        if head.endswith("e") and not head.endswith(("ee", "ye", "oe")):
            s, p, pp, g = head + "s", head + "d", head + "d", head[:-1] + "ing"
        elif re.search(r"[^aeiou]y$", head):
            s, p, pp, g = head[:-1] + "ies", head[:-1] + "ied", head[:-1] + "ied", head + "ing"
        elif head.endswith(("s", "x", "z", "ch", "sh", "o")):
            s, p, pp, g = head + "es", head + "ed", head + "ed", head + "ing"
        elif re.search(r"[^aeiou][aeiou][bdgmnprt]$", head) and len(head) <= 4:
            s, p, pp, g = head + "s", head + head[-1] + "ed", head + head[-1] + "ed", head + head[-1] + "ing"
        else:
            s, p, pp, g = head + "s", head + "ed", head + "ed", head + "ing"
    return {head + tail: verb, s + tail: verb, p + tail: verb, pp + tail: verb, g + tail: verb}


def plural(noun: str) -> str:
    head = noun.split(" ")[-1]
    pre = noun[: len(noun) - len(head)]
    if re.search(r"[^aeiou]y$", head):
        return pre + head[:-1] + "ies"
    if head.endswith(("s", "x", "z", "ch", "sh")):
        return pre + head + "es"
    return pre + head + "s"


def protected_words() -> set[str]:
    prot = set(STOP) | {w.lower() for ws in ATOMIC.values() for w in ws} | {p.lower() for p in COMMON_PROPS}
    for m in modreg.load_modules().values():
        prot |= {k.lower() for k in m.kinds} | {k.lower() for k in m.keywords}
        prot |= {a.lower() for a in (m.name, *m.aliases)}
        prot |= {p.lower() for p in m.suggested_props}
    return prot


# ------------------------------------------------------------------------------------ wordnet
def wordnet():
    if "--wordnet" not in sys.argv:           # OFF by default: measured too noisy (see README of lexicon)
        return None
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("test")
        return wn
    except Exception as e:                                   # noqa: BLE001
        print(f"[lexicon] WordNet not available ({e}); building the curated + inflection part only")
        return None


def wn_expand(wn, seed: str, pos: str, senses: int = 2) -> set[str]:
    """Synonyms of `seed` that agree with it on the primary meaning (mutual first-sense test)."""
    out: set[str] = set()
    sy = wn.synsets(seed.replace(" ", "_"), pos)[:senses]
    for ss in sy:
        for lem in ss.lemmas():
            name = lem.name().lower().replace("_", " ")
            if name == seed or not re.fullmatch(r"[a-z]+(?: [a-z]+)?", name):
                continue
            own = wn.synsets(lem.name(), pos)[:1]
            if own and own[0] == ss:                         # its main sense is this one
                out.add(name)
    return out


# ------------------------------------------------------------------------------------ build
def main() -> int:
    wn = wordnet()
    prot = protected_words()
    rows: dict[str, tuple[str, str, str]] = {}               # from -> (to, class, source)
    clash: dict[str, set[str]] = defaultdict(set)            # from -> targets (for ambiguity removal)

    def add(frm: str, to: str, cls: str, src: str) -> None:
        frm = frm.strip().lower()
        to = to.strip().lower()
        if not frm or frm == to or frm in prot or len(frm) < 2:
            return
        if not re.fullmatch(r"[a-z0-9][a-z0-9' \-]*", frm):
            return
        clash[frm].add(to)
        old = rows.get(frm)
        if old is None or (old[2] != "curated" and src == "curated"):
            rows[frm] = (to, cls, src)

    # curated + inflections
    for canon, alts in VERBS.items():
        for v in alts:
            add(v, canon, "verb", "curated")
            for f, base in forms(v).items():
                add(f, canon, "verb", "inflection")
    for canon in VERBS:                                      # inflections of the canonical verbs themselves
        for f in forms(canon):
            add(f, canon, "verb", "inflection")
    NO_INFLECT = {"change", "state", "call", "name", "position", "use", "work", "target", "test", "mean", "update", "place", "list"}
    for tok, words in ATOMIC.items():                        # inflections of every core verb word
        if tok in ("CREATE", "DELETE", "CONNECT", "DISCONNECT", "SET", "MOVE", "RENAME", "SHOW", "BUILD", "RUN", "UNDO"):
            for w in words:
                if w in NO_INFLECT:
                    continue
                canon = {"CREATE": "create", "DELETE": "delete", "CONNECT": "connect", "DISCONNECT": "disconnect",
                         "SET": "set", "MOVE": "move", "RENAME": "rename", "SHOW": "show", "BUILD": "build",
                         "RUN": "run", "UNDO": "undo"}[tok]
                for f in forms(w):
                    if f != w:
                        add(f, w if w in prot else canon, "verb", "inflection")
    for canon, alts in PROPS.items():
        for a in alts:
            add(a, canon, "prop", "curated")
    for canon, alts in KINDS.items():
        for a in alts:
            add(a, canon, "kind", "curated")
            add(plural(a), plural(canon), "kind", "curated")
    for canon, alts in ADJECTIVES.items():
        for a in alts:
            add(a, canon, "adj", "curated")

    # wordnet expansion of the seeds
    if wn:
        for canon in VERBS:
            for w in wn_expand(wn, canon, "v"):
                add(w, canon, "verb", "wordnet")
                for f, base in forms(w).items():
                    add(f, canon, "verb", "inflection")
        for canon in KINDS:
            if " " not in canon:
                for w in wn_expand(wn, canon, "n"):
                    add(w, canon, "kind", "wordnet")
                    add(plural(w), plural(canon), "kind", "wordnet")
        for canon in ADJECTIVES:
            for w in wn_expand(wn, canon, "a") | wn_expand(wn, canon, "s"):
                add(w, canon, "adj", "wordnet")

    # ambiguity: a word that points to two different targets is not safe to rewrite (curated wins)
    dropped = 0
    for frm, tos in clash.items():
        if len(tos) > 1 and frm in rows and rows[frm][2] != "curated":
            del rows[frm]
            dropped += 1

    OUT.mkdir(parents=True, exist_ok=True)
    by_class: dict[str, list] = defaultdict(list)
    for frm, (to, cls, src) in sorted(rows.items()):
        by_class[cls].append((frm, to, src))
    for cls, items in by_class.items():
        with open(OUT / f"{cls}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("# from\tto\tsource   (generated by tools/build_lexicon.py - edit the seeds there)\n")
            for frm, to, src in items:
                f.write(f"{frm}\t{to}\t{src}\n")
    total = sum(len(v) for v in by_class.values())
    src_count = defaultdict(int)
    for _, (_, _, s) in rows.items():
        src_count[s] += 1
    print(f"[lexicon] {total} rewrites  ({', '.join(f'{k}: {len(v)}' for k, v in sorted(by_class.items()))})")
    print(f"[lexicon] by source: {dict(src_count)}   ambiguous dropped: {dropped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
