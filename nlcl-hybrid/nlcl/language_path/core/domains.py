"""Domain vocabulary refresh (v5.1): domains grow from the web, gated.

The v5.0 complaint was that every domain kind list was hand-written and
frozen.  This module adds the missing plumbing:

  ``python -m nlcl domains list``              every domain, its kinds, and
                                               which kinds arrived via refresh
  ``python -m nlcl domains refresh <word>``    research the word on the open
                                               web (the v2.8+ research ladder:
                                               dictionaryapi -> wiktionary ->
                                               wikipedia -> ... with an offline
                                               cache of real fetched
                                               definitions), propose the
                                               domain + kind, then GATE it:
                                               G1 the probe sentence
                                               "create a <word> called x"
                                               must parse to a CREATE op with
                                               no errors; G2 no collision with
                                               an existing kind, keyword or
                                               alias; G3 the write is
                                               additive JSON (no code file is
                                               rewritten).  Only then does the
                                               kind join the module vocabulary,
                                               and every nlcl boot replays it
                                               from ``kb/extra_kinds.json``.

The gate is deliberately weaker than the code-evolution G1-G4 of v5.0 - what
is admitted is *vocabulary*, not code: a kind that parses and does not
collide.  Hand-written templates still generate the artefacts; the parser
and the state model accept the new word immediately.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_EXTRA = Path(__file__).parent / "kb" / "extra_kinds.json"


def _extra_path() -> Path:
    return Path(os.environ.get("NLCL_EXTRA_KINDS", str(_EXTRA)))


def load_extra_kinds() -> dict[str, dict[str, str]]:
    try:
        return json.loads(_extra_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def apply_extra_kinds(registry: dict) -> None:
    """Merge the refreshed vocabulary into the live module registry."""
    for domain, kinds in load_extra_kinds().items():
        m = registry.get(domain)
        if m is None:
            continue
        for kind, desc in kinds.items():
            if kind in m.kinds or kind in (m.keywords or ()):
                continue
            m.kinds[kind] = {"description": str(desc)}
            if hasattr(m, "keywords") and isinstance(m.keywords, tuple):
                try:
                    m.keywords = m.keywords + (kind,)
                except Exception:
                    pass


def _probe_parse_ok(word: str, registry: dict) -> bool:
    """G1: the probe sentence must parse to a CREATE op with no errors."""
    try:
        from .ir import SystemState
        from .parser import RuleParser
        from .tokens import Vocabulary
        p = RuleParser(Vocabulary(None), registry)
        st = SystemState()
        res = p.parse(f"create a {word} called x", st)
        return bool(res.ops) and res.ops[0].action == "CREATE" and not res.errors
    except Exception:
        return False


def _collision_free(word: str, registry: dict) -> tuple[bool, str]:
    """G2: no existing kind/keyword/alias may be shadowed."""
    for name, m in registry.items():
        if word in (m.kinds or {}):
            return False, f"already a kind of '{name}'"
        if word in (getattr(m, "keywords", ()) or ()):
            return False, f"already a keyword of '{name}'"
        if word in (getattr(m, "aliases", ()) or ()):
            return False, f"already an alias of '{name}'"
    return True, ""


def refresh(word: str, domain: str | None = None, offline: bool = False) -> dict:
    """Research a word, propose domain+kind, gate, commit.  Returns a report."""
    word = str(word).strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_\-]{2,}", word):
        return {"ok": False, "reason": f"'{word}' is not a kind-shaped word"}
    from .modules import load_modules
    registry = load_modules()
    ok, why = _collision_free(word, registry)
    if not ok:
        return {"ok": False, "reason": why}

    if offline:
        os.environ.setdefault("NLCL_GROWTH_OFFLINE", "1")
    try:
        from .autonomy.webresearch import WebResearcher, propose_growth
        hit = WebResearcher().research(word)
    except Exception as e:                                   # network down: say so, refuse
        return {"ok": False, "reason": f"research ladder unreachable: {str(e)[:160]}"}
    if hit is None:
        return {"ok": False, "reason": f"no source on the ladder knows the word '{word}'"}

    prop = propose_growth(hit, registry)
    if prop is None or getattr(prop, "kind", None) is None:
        return {"ok": False, "reason": f"the sources do not read '{word}' as a noun of any domain"}
    dom = domain or getattr(prop, "domain", None)
    if dom and dom not in registry:
        return {"ok": False, "reason": f"no domain named '{dom}' (domains: {', '.join(sorted(registry))})"}
    dom = dom or getattr(prop, "domain", None)
    if dom is None:
        return {"ok": False, "reason": "could not decide which domain the word belongs to"}

    if not _probe_parse_ok(word, registry):
        return {"ok": False, "reason": "gate G1 failed: the probe sentence would not parse cleanly"}

    desc = (getattr(prop, "gloss", None) or hit.gloss or "")[:200] or f"{word} (refreshed from the web)"
    extra = load_extra_kinds()
    extra.setdefault(dom, {})[word] = desc
    p = _extra_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        return {"ok": False, "reason": f"could not persist: {e}"}
    apply_extra_kinds(registry)
    return {"ok": True, "domain": dom, "kind": word, "description": desc, "source": hit.source,
            "note": "kind admitted through G1 (probe parse) + G2 (no collision); "
                    "reboot or a new session picks it up; rolled back by deleting the entry in kb/extra_kinds.json"}


def status() -> list[str]:
    from .modules import load_modules
    registry = load_modules()
    extra = load_extra_kinds()
    out = ["domains and their vocabulary (kinds):"]
    for name in sorted(registry):
        m = registry[name]
        kinds = list(m.kinds)
        extra_k = extra.get(name, {})
        line = f"  {name:10} {len(kinds):3} kinds: {', '.join(kinds[:14])}"
        if len(kinds) > 14:
            line += f" ... (+{len(kinds) - 14})"
        out.append(line)
        if extra_k:
            out.append(f"             refreshed from the web: {', '.join(extra_k)}")
    if extra:
        out.append(f"refresh ledger: {_extra_path()}")
    out.append("refresh a word:  python -m nlcl domains refresh <word> [--domain <name>]")
    return out
