"""The semantic safety gate (v5.1).

The v5.0 parser was honest about its *doubt* only after a mis-parse had
already produced plausible-looking IR.  The gate closes that hole with three
read-only layers around the existing rule engine (which is untouched):

  classify()      whole-sentence pre-classification: QUESTION / NEGATED /
                  HYPOTHETICAL / COMMAND.  A question about the system is
                  answered (QUERY op) - never *executed* ("is the lamp on?"
                  used to turn the lamp on).  A negated command ("never
                  delete the knight") used to DELETE the knight; it now
                  refuses with the reason.  "what if ..." counterfactuals
                  refuse with a note.

  rescue()        a fallback for doubtful readings ONLY (the same
                  zero-regression contract as the grammar graph): politeness
                  prefixes ("could you ...", "I want you to ...") are
                  stripped and the sentence re-parsed, "I want X to have Y"
                  is canonicalised to "X has Y".  Sentences the frames
                  already read correctly are never re-read.

  finalize()      post-parse calibration of every SET op: glued keys
                  ("knigth_helth", "more_health", "to") are recovered by
                  fuzzy resolution (Damerau-Levenshtein <= 2) when every
                  fragment resolves, refused with a clarification
                  otherwise; near-miss property names auto-correct with a
                  note; entity targets fuzzy-resolve; unknown single-word
                  keys are flagged (they weigh less, so hybrid mode consults
                  the LLM instead of executing silently); numeric-valued
                  unknown keys with no target are refused as
                  unknown-kind creations with a hint.

Everything here is deterministic, offline, and additive: no existing frame,
regex or gate was modified to make room for it.
"""
from __future__ import annotations

import re

from .ir import Op, SystemState, singular

# --------------------------------------------------------------------------- shapes

_HYPOTHETICAL = re.compile(r"^(?:what\s+if|suppose|imagine|assuming)\b", re.I)
# 'when' is deliberately NOT in the wh-start set: in NLCL a leading 'when ...'
# is always a behaviour clause, never a question.
_WH_START = re.compile(r"^(what|how|who|which|where|why|whom|whose)\b", re.I)
_INV_AUX = re.compile(r"^(is|are|am|was|were|do|does|did|can|could|will|would|shall|should|may|might|has|have)\b", re.I)
_LEADING_NEGATOR = re.compile(r"^(?:don'?t|do\s+not|doesn'?t|did\s+not|didn'?t|never|must\s+not|stop\s+creating)\b", re.I)
_NO_LONGER = re.compile(r"\bno\s+longer\b", re.I)

# polite wrappers: stripped only in the rescue path (never for sentences the
# frames already read correctly)
_POLITE_PREFIX = re.compile(
    r"^(?:please|kindly|could\s+you|can\s+you|would\s+you|will\s+you"
    r"|i\s+(?:would\s+like|want|need|wish)\s+to|i'?d\s+(?:like|love)\s+to"
    r"|let'?s|let\s+us)\s+", re.I)
_WANT_HAVE = re.compile(
    r"^(?:i|we)\s+(?:want|need|would\s+like|wish)\s+(.+?)\s+to\s+(have|be|become|get)\s+(.+)$", re.I)

# question patterns answered from the live state (read-only)
Q_HOWMUCH = re.compile(r"^how\s+(?:much|many)\s+([\w ]+?)\s+(?:does|do|did|has|have)\s+(?:the\s+)?([\w ]+?)\s+(?:have|has|hold|got|cost|weigh)\??$", re.I)
Q_WHAT_POSSESSIVE = re.compile(r"^what(?:'?s| is| are)\s+(?:the\s+)?([\w ]+?)'?s\s+([\w ]+?)\??$", re.I)
Q_WHAT_OF = re.compile(r"^what(?:'?s| is| are)\s+(?:the\s+)?([\w ]+?)\s+of\s+(?:the\s+)?([\w ]+?)\??$", re.I)
Q_IS_IT = re.compile(r"^(?:is|are|was|were)\s+(?:the\s+)?([\w ]+?)\s+([\w ]+?)\??$", re.I)
Q_DOES_HAVE = re.compile(r"^(?:does|do)\s+(?:the\s+)?([\w ]+?)\s+(?:have|has|got)\s+([\w ]+?)\??$", re.I)

# glued-key families
_MORE_LESS = re.compile(r"^(?:more|less|extra|fewer|additional)_([a-z][\w]*)$", re.I)
_RID = re.compile(r"^(?:get_rid|rid_of|get_rid_of|take_away|throw_away)$", re.I)
_STOPWORDS = {"to", "get", "rid", "what", "s", "now", "have", "has", "is", "the",
              "a", "an", "of", "my", "your", "his", "its", "their", "this", "that",
              "lose", "want", "needs", "should", "must", "will", "just", "very"}
_NUMWORD = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}

_VERBISH_HINTS = ("create a <domain> <kind>", "increase <name> <prop> by N", "delete <name>")


def classify(text: str) -> str:
    """COMMAND | QUESTION | NEGATED | HYPOTHETICAL (whole-sentence, cheap)."""
    t = text.strip()
    if not t:
        return "COMMAND"
    if _HYPOTHETICAL.match(t):
        return "HYPOTHETICAL"
    if _NO_LONGER.search(t):
        return "NEGATED"
    if _LEADING_NEGATOR.match(t):
        return "NEGATED"
    if _WH_START.match(t):
        return "QUESTION"
    if _INV_AUX.match(t):
        return "QUESTION"
    return "COMMAND"


# --------------------------------------------------------------------------- fuzzy distance

def damerau(a: str, b: str, cap: int = 2) -> int:
    """Damerau-Levenshtein distance, capped: returns cap+1 when farther."""
    a, b = a.lower(), b.lower()
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2 = None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if prev2 and i > 1:
            for j in range(1, len(b)):
                if a[i - 2] == b[j - 1] and a[i - 1] == b[j - 2]:
                    cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    d = prev[-1] if isinstance(prev, list) and prev else 0
    return d if d <= cap else cap + 1


def _fuzzy_match(word: str, candidates, cap: int = 2):
    """Unique candidate within distance cap: (candidate, distance) or None.

    Deterministic by construction: every candidate is scored first, and the
    tie check happens only at the *final* best distance (an early abort on a
    mid-scan tie would make the result depend on set iteration order, i.e. on
    PYTHONHASHSEED).
    """
    word = str(word).lower()
    scored: dict[str, int] = {}
    for c in candidates:
        d = damerau(word, str(c), cap)
        if 0 < d <= cap:
            scored[str(c).lower()] = d
    if not scored:
        return None
    m = min(scored.values())
    winners = sorted(c for c, d in scored.items() if d == m)
    if len(winners) != 1:
        return None
    return winners[0], m


def _entities(state: SystemState):
    return list(state.entities.values())


def _resolve_entity(name: str, state: SystemState):
    name = name.strip().lower()
    exact = [e for e in _entities(state)
             if name in (e.id, e.name.lower(), e.kind.lower()) or singular(name) == e.kind.lower()]
    if len(exact) == 1:
        return exact[0], False
    if exact:
        return exact[0], False
    names = [e.name for e in _entities(state)]
    m = _fuzzy_match(name, names, 2)
    if m:
        e = next(e for e in _entities(state) if e.name == m[0])
        return e, True
    return None, False


# --------------------------------------------------------------------------- QUERY op

def query_op(text: str, state: SystemState):
    """A question about the system's own state -> read-only QUERY op (or None)."""
    t = text.strip().rstrip("?.! ").lower()
    t = re.sub(r"\s+", " ", t)
    prop = name = None
    m = Q_HOWMUCH.match(t)
    if m:
        prop, name = m.group(1), m.group(2)
    if prop is None:
        m = Q_WHAT_POSSESSIVE.match(t)
        if m:
            name, prop = m.group(1), m.group(2)
    if prop is None:
        m = Q_WHAT_OF.match(t)
        if m:
            prop, name = m.group(1), m.group(2)
    if prop is None:
        m = Q_IS_IT.match(t)
        if m and len(m.group(2).split()) <= 2:
            name, prop = m.group(1), m.group(2)
    if prop is None:
        m = Q_DOES_HAVE.match(t)
        if m:
            name, prop = m.group(1), m.group(2)
    if prop is None:
        return None
    ent, fuzzy = _resolve_entity(name, state)
    if ent is None:
        return None
    prop = prop.strip()
    if prop.endswith((" much", " many")):
        prop = prop.rsplit(" ", 1)[0]
    props = {"prop": prop, "fuzzy_entity": fuzzy}
    return Op("QUERY", target=ent.name, props=props)


def refusal(note: str) -> str:
    return note


# --------------------------------------------------------------------------- rescue (doubt-only fallback)

def rescue_needed(res) -> bool:
    """Doubt about the default reading: no ops, errors, or glue keys."""
    if res is None:
        return True
    if not getattr(res, "ops", None):
        return True
    if getattr(res, "errors", None):
        return True
    for op in res.ops:
        if op.action == "SET":
            for k in (op.props or {}):
                if not str(k).startswith("__") and wordish_key(str(k)):
                    return True
    return False


def wordish_key(k: str) -> bool:
    """A SET key that looks like glued sentence fragments, not a property name."""
    k = str(k)
    if not k or k.startswith("__"):
        return False
    parts = re.split(r"[_\s]+", k)
    if len(parts) > 1:
        return True            # multi-word glue: 'knigth_helth', 'more_health'
    if k.lower() in _STOPWORDS:
        return True            # 'to', 'get', 'what'
    return False


def rescue(text: str, state, parser) -> object:
    """Politeness-stripped / canonicalised re-parse of a doubtful sentence.

    Returns a ParseResult or None.  Only re-reads when the strip actually
    changes the sentence; the original reading otherwise stands.
    """
    t = text.strip()
    m = _WANT_HAVE.match(t)
    if m:
        rest = m.group(3).strip()
        name = m.group(1).strip()
        # "I want the knight to have 20 health" -> "the knight's health is 20"
        # (a possessive SET the frames already read correctly); "to be fast"
        # -> "make the knight fast" (the known fuzzy frame).  The bare
        # "X has Y" phrasing is NOT used: 'has' tokenises as WITH and would
        # read as a creation.
        t2 = None
        mm = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s+([a-z_][\w]*)", rest)
        if mm:
            t2 = f"{name}'s {mm.group(2)} is {mm.group(1)}"
        elif m.group(2).lower() in ("be", "become") and re.fullmatch(r"[a-z][\w ]*", rest):
            t2 = f"make {name} {rest}"
        if t2:
            res2 = parser._parse_core(t2, state, 1)
            if res2 is not None and res2.ops and not wordish_ops(res2.ops, state) \
                    and all(o.action in ("SET",) for o in res2.ops):
                res2.notes.append(f"read '{text.strip()}' as '{t2}'")
                return res2
    t2 = t
    for _ in range(3):
        m2 = _POLITE_PREFIX.match(t2)
        if not m2:
            break
        t2 = t2[m2.end():]
    if t2 and t2 != t:
        res2 = parser._parse_core(t2, state, 1)
        if res2 is not None and res2.ops and not wordish_ops(res2.ops, state):
            res2.notes.append(f"read '{t.strip()}' as '{t2}'")
            return res2
    return None


def wordish_ops(ops, state) -> bool:
    for op in ops:
        if op.action == "SET":
            for k in (op.props or {}):
                if not str(k).startswith("__") and wordish_key(str(k)):
                    return True
    return False


# --------------------------------------------------------------------------- finalize: SET calibration

def _valid_props(target, state, modules) -> set:
    valid = set()
    try:
        from .weights import known_props
        valid |= set(known_props())
    except Exception:
        pass
    for e in _entities(state):
        valid |= set(e.props)
    if target is not None:
        for e in _entities(state):
            if e.name.lower() == str(target).lower() or e.id == str(target):
                valid |= set(e.props)
                mod = modules.get(e.domain)
                if mod is not None:
                    valid |= set(getattr(mod, "suggested_props", ()) or ())
    return valid


def _fuzzy_adjectives() -> set:
    try:
        from . import fuzzy
        words = set(fuzzy.ADJECTIVES) if hasattr(fuzzy, "ADJECTIVES") else set()
        kb = getattr(fuzzy, "KB", None)
        if kb is not None:
            try:
                words |= set(kb.fuzzy_words())
            except Exception:
                pass
        return words
    except Exception:
        return set()


def finalize(res, state, modules) -> None:
    """Calibrate every SET op in place: recover, correct, or refuse-with-reason."""
    if res is None:
        return
    # clause texts that request a vague/unknown ADJECTIVE ("make it awesome",
    # "be smarter") - used to refuse their boolean-ised form below
    vague_adj_clauses = [c for c, _f, _t in (getattr(res, "clauses", None) or [])
                         if re.match(r"^(?:make|be|is|are)\b", c.strip(), re.I)]
    adjectives = _fuzzy_adjectives()
    kept: list[Op] = []
    for op in res.ops:
        if op.action in ("DELETE", "DISCONNECT"):
            # target hygiene: strip a leading count ("remove one ghost"), then
            # fuzzy-resolve a near-miss name ("delet knigth")
            if op.target:
                tname = str(op.target).strip()
                stripped = re.sub(r"^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+", "", tname)
                if stripped != tname:
                    op.target = stripped
                    res.notes.append(f"read '{tname}' as '{stripped}'")
                ent, was_fuzzy = _resolve_entity(str(op.target), state)
                if ent is not None and was_fuzzy:
                    res.notes.append(f"read '{op.target}' as '{ent.name}'")
                    op.target = ent.name
            kept.append(op)
            continue
        if op.action != "SET":
            kept.append(op)
            continue
        props = dict(op.props or {})
        notes: list[str] = []
        errors: list[str] = []
        refused: list[str] = []

        # ---- a parent that is not an entity and carries several words is
        # sentence material ("teleport hero to mars instantly" -> parent='mars
        # instantly'): refuse the op loudly instead of attaching nonsense
        if op.action == "SET" and op.parent and str(op.parent).strip():
            pp = str(op.parent).strip()
            if len(pp.split()) > 1 and _resolve_entity(pp, state)[0] is None:
                res.errors.append(f"'{pp}' is not a single existing thing to put something inside;"
                                   f" nothing was changed")
                continue
        # ---- target recovery: fuzzy entity name ("knigth" -> knight, "1 ghost" -> ghost)
        target = op.target
        if target is not None and str(target).strip():
            tname = str(target).strip()
            stripped = re.sub(r"^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+", "", tname)
            if stripped != tname:
                tname = stripped
                notes.append(f"read '{str(target).strip()}' as '{tname}'")
            ent, was_fuzzy = _resolve_entity(tname, state)
            if ent is not None and was_fuzzy:
                target = ent.name
                notes.append(f"read '{tname}' as '{ent.name}'")

        # ---- a target-less SET whose key glued the entity name into the property
        # ("knigth helth is 20" -> key 'knigth_helth', target None)
        if target is None and props:
            for k in list(props):
                if not wordish_key(k):
                    continue
                parts = [p for p in re.split(r"[_\s]+", str(k)) if p]
                if not (2 <= len(parts) <= 3):
                    continue
                ent_m = _fuzzy_match(parts[0], [e.name for e in _entities(state)], 2)
                if ent_m is None:
                    continue
                ent = next(e for e in _entities(state) if e.name == ent_m[0])
                rest = "_".join(parts[1:])
                if len(rest) < 3:
                    continue
                valid_ent = _valid_props(ent.name, state, modules)
                # distance 1 only: 'helth'->'health' is a typo; 'heater'->'heat'
                # (distance 2) is an intentionally NEW property, not a typo
                pm = _fuzzy_match(rest, valid_ent, 1)
                if pm is None and rest not in valid_ent:
                    continue
                fixed = str(rest) if rest in valid_ent else str(pm[0])
                v = props.pop(k)
                props[fixed] = v
                target = ent.name
                notes.append(f"read '{parts[0]}' as '{ent.name}'")
                if fixed != rest:
                    notes.append(f"read '{rest}' as '{fixed}'")
                break

        # ---- key-by-key calibration
        valid = _valid_props(target, state, modules)
        try:
            from . import grammar as _gm
            _modal_value = _gm.modal_value
        except Exception:
            def _modal_value(_v) -> bool:
                return False
        for k in list(props):
            if str(k).startswith("__"):
                continue
            key = str(k)
            low = key.lower()
            # modal glue: the value itself is verb-y sentence material
            # ("knight wants to be fast" -> wants='be fast') - the same
            # predicate the grammar layer's _wordish_props uses
            if _modal_value(props.get(k)) or low in ("wants", "needs", "should", "must"):
                errors.append(f"'{key}' carries modal sentence material ('{props.get(k)!r}'),"
                               f" not a property: rephrase as 'make {target or '<name>'} <adjective>'"
                               f" or '<name>'s <prop> is <value>'; nothing was changed for it")
                refused.append(k)
                continue
            m = _MORE_LESS.match(low)
            if m and (m.group(1) in valid or m.group(1) in adjectives):
                errors.append(f"'{key}' has no amount: use 'increase {target or '<name>'} {m.group(1)} by N'"
                              f" (or 'decrease ... by N'), nothing was changed")
                refused.append(k)
                continue
            if _RID.match(low):
                errors.append(f"'{key}': to remove something use 'delete <name>', nothing was changed")
                refused.append(k)
                continue
            if wordish_key(key):
                parts = [p for p in re.split(r"[_\s]+", key) if p]
                if len(parts) == 1 and low in _STOPWORDS:
                    errors.append(f"'{key}' is a filler word, not a property; nothing was changed for it")
                elif all(p.lower() in _STOPWORDS for p in parts):
                    errors.append(f"'{key}' looks like sentence glue, not a property;"
                                  f" rephrase (e.g. '{_VERBISH_HINTS[0]}'), nothing was changed")
                else:
                    errors.append(f"could not read '{key}' as a property of '{target or 'the system'}';"
                                  f" nothing was changed for it")
                refused.append(k)
                continue
            if key in valid:
                continue
            # an UNKNOWN key whose value is an unquoted multi-word string is
            # sentence material, not data ("teleport hero to mars instantly"
            # -> teleport='mars instantly'); quoted values parse to the same
            # str type, but a KNOWN key (text, label) was already let through
            v = props.get(k)
            if isinstance(v, str) and not isinstance(v, bool) and len(str(v).split()) > 1:
                errors.append(f"'{key}' = '{v}' reads as leftover sentence words, not a property;"
                               f" nothing was changed for it")
                refused.append(k)
                continue
            # single word, unknown: near-miss correct (distance 1 only: a
            # distance-2 'correction' too often eats intentional new props
            # like 'heater' -> 'heat'), vague adjective, or flag
            pm = _fuzzy_match(key, valid, 1) if len(key) >= 4 else None
            if pm is not None and len(str(pm[0])) >= 3:
                v = props.pop(k)
                props[str(pm[0])] = v
                notes.append(f"read '{key}' as '{pm[0]}'")
                continue
            if low in adjectives:
                notes.append(f"'{key}' is a vague adjective (kept; say 'make {target or 'it'} {key}'"
                             f" to use the fuzzy layer)")
                continue
            # "make it awesome" / "be smarter": an UNKNOWN adjective read as a
            # boolean property is the corpus' classic nonsense family - refuse it
            # with a teaching hint (verbless fragments like 'hero flibber' stay
            # allowed: no make/be clause asked for the adjective)
            if isinstance(props.get(k), bool) and vague_adj_clauses \
                    and any(re.search(rf"\b{re.escape(key)}\b", c, re.I) for c in vague_adj_clauses):
                errors.append(f"'{key}' is not a known adjective or property here:"
                               f" teach it with ':teach {key} SET' or use a known property;"
                               f" nothing was changed")
                refused.append(k)
                continue
            if target is None and isinstance(props.get(k), (int, float)) \
                    and singular(low) != low:
                # a plural unknown word with a number ("create 3 ghosts" ->
                # SET ghosts=3) is the classic unknown-kind creation mis-parse
                errors.append(f"unknown thing '{key}': name its domain (e.g. 'create a game {singular(key)}'"
                              f" called x') or teach the word with ':teach {singular(key)} CREATE'")
                refused.append(k)
                continue
            notes.append(f"new property '{key}' on '{target or 'the focused entity'}' (not in the vocabulary;"
                         " it will weigh less in hybrid mode)")
        for k in refused:
            props.pop(k, None)
        # drop ops that lost every key (errors already say why); a parent-only
        # SET ("make wheel a child of robot") legitimately carries no props
        if props or op.parent:
            op.props = props
            if target:
                op.target = target
            kept.append(op)
        elif not errors:
            errors.append(f"no properties left after validation; nothing was changed")
        for n in notes:
            if n not in res.notes:
                res.notes.append(n)
        for e in errors:
            if e not in res.errors:
                res.errors.append(e)
    res.ops = kept
    if res.errors or not res.ops:
        res.confident = False
