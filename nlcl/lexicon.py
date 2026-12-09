"""Loads the generated lexicon (nlcl/kb/lexicon/*.tsv) as phrase rewrites for the RewriteTable."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).parent / "kb" / "lexicon"
QUARANTINE: set = set()           # `from` phrases switched off by the autopilot (see autopilot.py)
USER: dict[str, list] = {}          # rewrites of enabled user modules (see usermod.py)
# rule growth (nlcl.autonomy.webresearch): [from-phrase] -> [to-phrase] rows the
# system learned from the open web, replayed on every boot (see RuleGrowth)
GROWN: list[tuple[list[str], list[str]]] = []


@lru_cache(maxsize=1)
def load() -> tuple[tuple[tuple[str, ...], tuple[str, ...], int], ...]:
    rules = []
    if DIR.exists():
        for f in sorted(DIR.glob("*.tsv")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                frm, to, *_ = line.split("\t")
                rules.append((tuple(frm.split()), tuple(to.split()), 1))
    return tuple(rules)


def rewrites() -> list[tuple[list[str], list[str], int]]:
    out = [(list(a), list(b), n) for a, b, n in load() if tuple(a) not in QUARANTINE]
    seen = {tuple(a) for a, _, _ in out}                       # built-in rows win over user-module rows
    for rules in USER.values():
        for a, b, n in rules:
            if tuple(a) not in seen and tuple(a) not in QUARANTINE:
                out.append((list(a), list(b), n))
                seen.add(tuple(a))
    # grown rows (learned from the open web) win over everything: their `from`
    # words were unknown to the built-in lexicon by construction
    for a, b in GROWN:
        if tuple(a) not in QUARANTINE:
            out.append((list(a), list(b), 1))
            seen.add(tuple(a))
    return out


def count() -> int:
    return len(load())
