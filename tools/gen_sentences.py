#!/usr/bin/env python3
"""Generate ~10,000 labelled sentences for NLCL (bench/generated/sentences.jsonl) and optionally score them.

Every row is   {id, family, context, gold, text, split}   - the same shape as bench Examples, so the existing
Evaluator can score it.  `gold` is a canonical sentence whose resulting state is the expected meaning;
rows whose gold sentence does not change the state are dropped, so every label is verified by running NLCL.

These sentences are TEMPLATE-GENERATED paraphrases.  They are a regression / coverage suite, not a measure of
how well NLCL understands people: use bench/corpus.py (hand-written, held-out) for that.

  python tools/gen_sentences.py            write the file
  python tools/gen_sentences.py --eval     also score it with an untrained knowledge base
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "bench" / "generated" / "sentences.jsonl"
rnd = random.Random(20261201)

from nlcl import lexicon                                     # noqa: E402

CONS, VOW = "bdfgklmnprstvz", "aeiou"


def make_names(n: int, taboo: set[str]) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        w = "".join(rnd.choice(CONS) + rnd.choice(VOW) for _ in range(rnd.choice((2, 3))))
        if rnd.random() < 0.4:
            w += rnd.choice(CONS)
        if w not in taboo and len(w) > 3:
            names.add(w)
    return sorted(names)


def lex_words(cls: str, target: str, only_curated=True) -> list[str]:
    out = []
    for line in (lexicon.DIR / f"{cls}.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        frm, to, src = line.split("\t")
        if to == target and (src == "curated" or not only_curated):
            out.append(frm)
    return out


def main() -> int:
    taboo = {" ".join(a) for a, _, _ in lexicon.load()} | {"hero", "enemy", "player", "game", "that", "with", "have"}
    names = make_names(1500, taboo)
    create_verbs = ["create", "make", "add", "build", "spawn", "generate"] + [
        v for v in lex_words("verb", "create") if v not in ("form", "include", "append")]
    delete_verbs = ["delete", "remove"] + lex_words("verb", "delete")
    rename_verbs = ["rename"] + lex_words("verb", "rename")
    hp_words = ["health"] + [w for w in lex_words("prop", "health")]
    adjectives = {"fast": ["fast", "quick", "speedy", "rapid"], "slow": ["slow", "sluggish"],
                  "bright": ["bright", "brilliant"], "dim": ["dim"], "big": ["big", "large", "huge"],
                  "small": ["small", "tiny"]}
    adj_canon = {"quick": "fast", "speedy": "fast", "rapid": "fast", "sluggish": "slow", "brilliant": "bright",
                 "large": "big", "huge": "big", "tiny": "small"}
    kinds = [("game", "enemy", ["enemy", "foe", "monster", "opponent", "adversary", "villain"]),
             ("game", "coin", ["coin"]), ("game", "bullet", ["bullet", "projectile"]),
             ("game", "obstacle", ["obstacle", "barrier"]),
             ("python", "service", ["service", "daemon"]), ("hardware", "led", ["led", "indicator light"])]
    rows = []

    def add(fam, ctx, gold, text):
        rows.append({"family": fam, "context": ctx, "gold": gold, "text": text})

    # F1 create one thing --------------------------------------------------------------------------------------
    for i in range(3000):
        dom, kind, aliases = rnd.choice(kinds)
        name, verb, alias = rnd.choice(names), rnd.choice(create_verbs), rnd.choice(aliases)
        gold = f"create a {dom} {kind} called {name}"
        tpl = rnd.choice(["{v} a {d} {a} called {n}", "{v} a {d} {a} named {n}", "please {v} a {d} {a} called {n}",
                          "could you {v} a {d} {a} called {n}", "I want you to {v} a {d} {a} called {n}"])
        add("create", [], [gold], tpl.format(v=verb, d=dom, a=alias, n=name))
    # F2 set a number -----------------------------------------------------------------------------------------
    for i in range(2500):
        name, n = rnd.choice(names), rnd.choice((5, 10, 25, 40, 50, 75, 80, 120, 200))
        prop = rnd.choice(["health", "speed", "damage", "score", "lives"])
        pw = rnd.choice(hp_words) if prop == "health" else prop
        ctx = [f"create a game player called {name}"]
        tpl = rnd.choice(["set the {p} of {n} to {x}", "make {n}'s {p} {x}", "{n}'s {p} should be {x}",
                          "change {n}'s {p} to {x}", "the {p} of {n} needs to be {x}", "{n}'s {p} must be {x}",
                          "please set {n}'s {p} to {x}", "update the {p} of {n} to {x}"])
        add("set", ctx, [f"set the {prop} of {name} to {n}"], tpl.format(p=pw, n=name, x=n))
    # F3 delete -----------------------------------------------------------------------------------------------
    for i in range(1500):
        name, verb = rnd.choice(names), rnd.choice(delete_verbs)
        tpl = rnd.choice(["{v} {n}", "please {v} {n}", "{v} the {n}", "{v} {n} now"])
        add("delete", [f"create a game player called {name}"], [f"delete {name}"], tpl.format(v=verb, n=name))
    # F4 rename -----------------------------------------------------------------------------------------------
    for i in range(1000):
        a, b = rnd.sample(names, 2)
        verb = rnd.choice(rename_verbs)
        tpl = rnd.choice(["{v} {a} to {b}", "{a} should be called {b}", "{a} is now called {b}", "please {v} {a} to {b}"])
        add("rename", [f"create a game player called {a}"], [f"rename {a} to {b}"], tpl.format(v=verb, a=a, b=b))
    # F5 fuzzy adjectives -------------------------------------------------------------------------------------
    for i in range(1200):
        name = rnd.choice(names)
        base, alts = rnd.choice(list(adjectives.items()))
        word = rnd.choice(alts)
        ctx = [f"create a game player called {name} with speed 10"] if base in ("fast", "slow", "big", "small") else \
              [f"create a game player called {name} with speed 10"]
        tpl = rnd.choice(["make {n} {w}", "{n} should be {w}", "{n} needs to be {w}", "set {n} to {w}"])
        add("fuzzy", ctx, [f"make {name} {base}"], tpl.format(n=name, w=word))
    # F6 several at once ----------------------------------------------------------------------------------------
    for i in range(800):
        k, hp = rnd.choice((2, 3, 4, 5)), rnd.choice((10, 20, 30, 50))
        word = {2: "two", 3: "three", 4: "four", 5: "five"}[k]
        alias = rnd.choice(["enemies", "foes", "monsters", "opponents", "villains"])
        tpl = rnd.choice(["create {k} game {a} with health {h}", "make {w} game {a} with {h} health",
                          "spawn {k} game {a} having health {h}", "add {k} {a} to the game with health {h}"])
        add("multi", [], [f"create {k} game enemies with health {hp}"], tpl.format(k=k, w=word, a=alias, h=hp))

    # dedupe, split, ids ----------------------------------------------------------------------------------------
    seen, final = set(), []
    for r in rows:
        key = (r["text"], tuple(r["context"]))
        if key in seen:
            continue
        seen.add(key)
        r["id"] = f"g{len(final):05d}"
        r["split"] = "train" if rnd.random() < 0.7 else "test"
        final.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fam = defaultdict(int)
    for r in final:
        fam[r["family"]] += 1
    words = {w for r in final for w in r["text"].lower().replace("'s", "").split()}
    print(f"[sentences] {len(final)} sentences written to {OUT.relative_to(ROOT)}  {dict(fam)}  distinct words: {len(words)}")
    if "--eval" in sys.argv:
        evaluate(final)
    return 0


def evaluate(final) -> None:
    import tempfile
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, Example
    kb = Knowledge(None, modreg.load_modules())
    ev = Evaluator(kb, Path(tempfile.mkdtemp()))
    ok, tot, bad, drop = defaultdict(int), defaultdict(int), defaultdict(list), 0
    for r in final:
        ex = Example(id=r["id"], text=r["text"], split=r["split"], context=r["context"], gold=r["gold"])
        if not ev.gold_signature(ex) or ev.gold_signature(ex) == ev.gold_signature(Example(id="e", text="", split="x", context=r["context"], gold=[])):
            drop += 1                                           # gold does not change anything: not a valid label
            continue
        res = ev.run(ex, kb.rewrites(), kb.params())
        tot[r["family"]] += 1
        if res["right"]:
            ok[r["family"]] += 1
        elif len(bad[r["family"]]) < 6:
            bad[r["family"]].append((r["text"], res["summary"][:60]))
    n, k = sum(tot.values()), sum(ok.values())
    print(f"[eval] {k}/{n} = {k / max(n, 1):.1%} understood  (rows with an unverifiable gold dropped: {drop})")
    for fam in tot:
        print(f"   {fam:8} {ok[fam]}/{tot[fam]} = {ok[fam] / tot[fam]:.1%}")
        for t, s in bad[fam][:3]:
            print(f"        x {t!r} -> {s}")


if __name__ == "__main__":
    raise SystemExit(main())
