"""Lean D1 replay search for the distillation admission path.

v5.3's ``discover.distill`` induced a phrase rewrite with the full runtime
(KB, shell candidates, module registry). The hybrid language path keeps the
same contract — find a rewrite rule (phrase -> known atomic verb or nothing)
that makes the OFFLINE rule core produce the teacher's recorded ops — but
replays it through this package's own parser, so no runtime/module
dependencies are pulled in.
"""
from __future__ import annotations

import re


def _op_key(ops: list) -> tuple:
    from .ir import Op
    key = []
    for o in ops:
        o = o if isinstance(o, Op) else Op.from_dict(o)
        key.append((o.action, str(o.name or o.target or ""), tuple(sorted((o.props or {}).items()))))
    return tuple(key)


def distill(session, text: str, gold_ops: list, max_trials: int = 2500):
    """Find a rewrite rule that makes ``text`` parse to ``gold_ops`` offline.

    Returns (from_words, to_words) or None. Stores nothing; the caller
    (DistillationEngine.admit) decides after D2/D3.
    """
    parser = session.parser
    state = session.state
    words = re.findall(r"[A-Za-z][\w'\-]*", text.lower())
    # candidate targets: known atomic action heads (verbs) or deletion
    action_heads = set()
    from .tokens import ATOMIC
    for _tok, ws in ATOMIC.items():
        action_heads.update(w.lower() for w in ws)
    targets = [""] + sorted(action_heads)
    grams: list[list[str]] = []
    for n in (1, 2, 3):
        for i in range(len(words) - n + 1):
            grams.append(words[i:i + n])
    gold = _op_key(gold_ops)
    base = list(parser.rewrites)
    tried = 0
    for g in grams:
        if all(parser.vocab.atomic(w) for w in g):
            continue  # already-known words are not learnable material
        for t in targets:
            tried += 1
            if tried > max_trials:
                return None
            parser.rewrites = sorted(base + [(g, [t] if t else [], 1)],
                                     key=lambda r: -len(r[0]))
            try:
                res = parser._parse_core(text, state, 1)
                if res is not None and res.ops and _op_key(res.ops) == gold:
                    return g, ([t] if t else [])
            finally:
                parser.rewrites = base
    return None
