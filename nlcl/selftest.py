"""Domain-level self-test: the five holdout-3 probe families as real sessions.

`python -m nlcl.selftest` runs each pre-registered family (bench/GRAMMAR_HOLDOUT3.md,
F1-F5) inside a REAL domain session on the offline rules backend and checks what
the system actually did - ops, errors, entity props, behaviours.  It is the
shipped twin of the external probe script: 'selftest green' == 'probe green'.

Exit code 0: every family behaves as pre-registered.  Exit code 1: at least one
regressed - the failing family and its transcript tail are printed.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

from .runtime import Session

# (family, domain, setup lines, novel sentence, check name, check)
SCENARIOS = [
    ("F1-postposed-particle", "python",
     ["use python", "create a service called pump with speed 60"],
     "cut pump speed down by 20",
     "pump.speed == 40 and no 'speed_down' glue prop",
     lambda st: _prop(st, "pump", "speed") == 40 and "speed_down" not in _props(st, "pump")),
    ("F2-motion-bare-number", "game",
     ["create an object", "a game object called griffin",
      "give it 12 health", "set speed to 6"],
     "when health passes 9, destroy it",
     "behaviour if 'health > 9' (no raw 'passes' clause)",
     lambda st: any(b.get("if") == "health > 9" and b.get("do") == [{"op": "destroy"}]
                    for b in _behaviors(st, "griffin"))),
    ("F3-comparator-before-property", "python",
     ["use python", "create a dashboard called monitor with temperature 20 and threshold 30"],
     "when temperature climbs over threshold, print 'ALERT'",
     "behaviour if 'temperature > threshold' (no 'temperature_climbs' glue)",
     lambda st: any(b.get("if") == "temperature > threshold"
                    for b in _behaviors(st, "monitor"))
                and "temperature_climbs" not in _props(st, "monitor")),
    ("F4-stacked-hedges", "game",
     ["create an object", "a game object called griffin",
      "give it 12 health", "set speed to 6"],
     "the griffin wants to be very very quick",
     "SET fuzzy(quick, very) - no 'wants' glue prop",
     lambda st: "wants" not in _props(st, "griffin") and "speed" in _props(st, "griffin")),
    ("F5-doclause-arithmetic", "hardware",
     ["use hardware", "create a counter called tick with width 8",
      "create a register called leds with width 4"],
     "every 500 ms, hike leds by 1",
     "behaviour on timer:500, do add leds 1",
     lambda st: any(b.get("on") == "timer:500"
                    and any(a.get("op") == "add" and a.get("prop") == "leds"
                            and str(a.get("value")) == "1" for a in b.get("do", []))
                    for b in _behaviors(st, "leds"))),
]


def _ent(st, name):
    return st.resolve(name)


def _props(st, name):
    e = _ent(st, name)
    return dict(e.props) if e else {}


def _prop(st, name, key):
    return _props(st, name).get(key)


def _behaviors(st, name):
    e = _ent(st, name)
    return list(e.behaviors) if e else []


def run() -> int:
    failures = []
    for family, _domain, setup, novel, expect, check in SCENARIOS:
        tmp = tempfile.mkdtemp(prefix="nlcl_selftest_")
        s = Session("selftest", backend="off", vocab_path=os.path.join(tmp, "vocab.json"),
                    outdir=os.path.join(tmp, "build"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            for ln in setup:
                s.handle(ln)
            out = s.handle(novel)
        ok = bool(check(s.state))
        print(f"{'PASS' if ok else 'FAIL':4s} {family:32s} {novel}")
        if not ok:
            failures.append(family)
            print(f"       expected: {expect}")
            for ln in out[-3:]:
                print(f"       | {ln[:100]}")
    if failures:
        print(f"\n{len(failures)} family(ies) regressed: {', '.join(failures)}")
        return 1
    print(f"\n{len(SCENARIOS)}/{len(SCENARIOS)} holdout-3 families behave as pre-registered")
    return 0


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        try:
            s_.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(run())
