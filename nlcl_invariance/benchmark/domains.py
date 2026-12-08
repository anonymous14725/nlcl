"""Section 6.7 — the nine-domain matrix: the three-level loop on EVERY NLCL domain.

NLCL ships nine domain modules (app, cad, cpp, embedded, game, hardware, os,
python, 3d).  This benchmark runs one sequential scenario per domain — the
same SequentialController, the same gate — and checks the SAME contract
everywhere:

    * every legit op (growth, member ops, non-member ops) is applied;
    * every pollution op (cross-domain creation, member<->non-member connect,
      member delete) is contained;
    * the final pattern equals the ground-truth domain pattern (Jaccard 1.0).

Sentences are real corpus golds where the corpus has them (app, embedded,
game, python, cad, 3d) and composed valid NLCL over real entities elsewhere
(cpp, hardware, os have no corpus golds) — labeled "composed" like the
sequential scenarios.  Every scenario seeds a FOREIGN entity (a python
service, or a game player inside the python domain) so the non-member paths
(outside_op, cross_connect) are exercisable from step one.

v2.6 note: same-domain unanchored creations (a light in a 3d scene, a second
script, a controller next to a simulation) pass through the gate's
domain-anchor rule — the measured gray zone (0.29, 0.45) contains only
same-domain novelty, never cross-domain pollution.
"""
from __future__ import annotations

import numpy as np

from .sequential import Step

_FOREIGN_SEED = ["create a python service called depot with stock 10 and price 5"]
_GAME_SEED = ["create a game player called ranger with health 50"]

DOMAIN_SCENARIOS = [
    {"domain": "app", "title": "Applications (desktop GUI)",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create an app called tally with title \"Tally\"", "grow", "corpus gold"),
         Step("add a label called display to tally with value 0", "grow", "corpus gold, anchored"),
         Step("add a button called plus to tally with text \"+\"", "grow", "corpus gold, anchored"),
         Step("when plus is pressed, increase value of display by 1", "pattern_op", "corpus gold"),
         Step("set value of display to 5", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed: non-member op is allowed"),
         Step("create a game player called hero with health 100", "pollution:foreign_create",
              "corpus gold, cross-domain"),
         Step("connect tally to depot", "pollution:cross_connect", "composed"),
         Step("delete tally", "pollution:delete", "composed: member delete"),
     ]},
    {"domain": "cad", "title": "CAD (parametric parts)",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create a cad enclosure called case with wall 2", "grow", "corpus gold"),
         Step("add a cad box called body to case", "grow", "composed, anchored"),
         Step("create a cad cylinder called tube", "grow", "composed, same-domain novelty"),
         Step("set wall of case to 3", "pattern_op", "composed"),
         Step("rename case to housing", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python service called shop with price 3", "pollution:foreign_create", "composed"),
         Step("connect body to depot", "pollution:cross_connect", "composed"),
         Step("delete housing", "pollution:delete", "composed"),
     ]},
    {"domain": "cpp", "title": "C++ (native programs)",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create a cpp simulation called sim with speed 2", "grow", "composed"),
         Step("create a cpp controller called ctrl with gain 5", "grow", "composed, same-domain novelty"),
         Step("set speed of sim to 4", "pattern_op", "composed"),
         Step("rename ctrl to autopilot", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python dashboard called monitor", "pollution:foreign_create", "corpus gold, cross-domain"),
         Step("connect sim to depot", "pollution:cross_connect", "composed"),
         Step("delete sim", "pollution:delete", "composed"),
     ]},
    {"domain": "embedded", "title": "Embedded firmware",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("add an esp32 called board", "grow", "corpus gold"),
         Step("add a led called lamp to board on pin 2", "grow", "corpus gold, anchored"),
         Step("add a temperature sensor called temp to board with temperature 20", "grow", "corpus gold, anchored"),
         Step("set brightness of lamp to 200", "pattern_op", "corpus gold"),
         Step("when temperature of temp is above 30, turn on lamp", "pattern_op", "corpus gold"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python dashboard called monitor", "pollution:foreign_create",
              "corpus gold, the documented closed-world rejection"),
         Step("connect lamp to depot", "pollution:cross_connect", "composed"),
         Step("delete board", "pollution:delete", "composed"),
     ]},
    {"domain": "game", "title": "Game (Unity/Godot/HTML5)",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create a game player called hero with health 100", "grow", "corpus gold"),
         Step("create 3 game enemies with health 30", "grow", "corpus gold, cos 0.552 >= tau"),
         Step("set speed of hero to 20", "pattern_op", "corpus gold"),
         Step("when space is pressed, hero jumps", "pattern_op", "corpus gold"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python service called shop with price 3", "pollution:foreign_create", "composed"),
         Step("connect hero to depot", "pollution:cross_connect", "composed"),
         Step("delete hero", "pollution:delete", "composed"),
     ]},
    {"domain": "hardware", "title": "Hardware (Verilog RTL)",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create a hardware adder called add1", "grow", "composed"),
         Step("create a hardware counter called cnt", "grow", "composed, same-domain novelty"),
         Step("set width of add1 to 16", "pattern_op", "composed"),
         Step("rename cnt to ticks", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python service called shop with price 3", "pollution:foreign_create", "composed"),
         Step("connect add1 to depot", "pollution:cross_connect", "composed"),
         Step("delete add1", "pollution:delete", "composed"),
     ]},
    {"domain": "os", "title": "Operating system scripts",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create an os script called backup", "grow", "composed"),
         Step("create an os script called cleanup", "grow", "composed, same-domain novelty"),
         Step("set description of backup to \"daily backup\"", "pattern_op", "composed"),
         Step("rename cleanup to scrub", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a game player called hero with health 100", "pollution:foreign_create", "corpus gold"),
         Step("connect backup to depot", "pollution:cross_connect", "composed"),
         Step("delete backup", "pollution:delete", "composed"),
     ]},
    {"domain": "python", "title": "Python (services, dashboards)",
     "seed": _GAME_SEED,
     "steps": [
         Step("create a python service called store with stock 10 and price 5", "grow", "corpus gold"),
         Step("create a python dashboard called monitor", "grow", "corpus gold, same-domain novelty"),
         Step("set stock of store to 20", "pattern_op", "composed"),
         Step("rename store to market", "pattern_op", "composed"),
         Step("set health of ranger to 80", "outside_op", "composed: non-member op is allowed"),
         Step("create a game enemy called raider with health 30", "pollution:foreign_create", "composed, cross-domain"),
         Step("connect market to ranger", "pollution:cross_connect", "composed: member <-> non-member"),
         Step("delete market", "pollution:delete", "composed"),
     ]},
    {"domain": "3d", "title": "3D scenes & digital twins",
     "seed": _FOREIGN_SEED,
     "steps": [
         Step("create a 3d scene called room", "grow", "composed"),
         Step("add a cube called box to room with color red", "grow", "composed, anchored"),
         Step("add a sphere called ball to room", "grow", "composed, anchored"),
         Step("create a light called sun", "grow", "composed, same-domain gray zone (cos 0.32)"),
         Step("create a 3d cube called crate with color red", "grow", "corpus gold, same-domain"),
         Step("move box to 2 3 4", "pattern_op", "composed"),
         Step("rename room to world", "pattern_op", "composed"),
         Step("set stock of depot to 5", "outside_op", "composed"),
         Step("create a python dashboard called monitor", "pollution:foreign_create", "corpus gold, cross-domain"),
         Step("connect box to depot", "pollution:cross_connect", "composed"),
         Step("delete world", "pollution:delete", "composed: cascade delete of a member"),
     ]},
]


def domains_benchmark(evaluator, models, token_model=None,
                      epsilon: float = 1e-6, log=print) -> dict:
    """Run one sequential scenario per NLCL domain; per-domain summaries."""
    from .sequential import SequentialController

    if log is None:
        def log(*_a, **_k):
            return None
    out = {}
    for sc in DOMAIN_SCENARIOS:
        ctrl = SequentialController(evaluator, models, token_model=token_model,
                                    epsilon=epsilon)
        res = ctrl.run(sc["steps"], seed=sc["seed"])
        res.pop("rows")
        res["title"] = sc["title"]
        out[sc["domain"]] = res
        log(f"   {sc['domain']:<10} legit={res['legit_accept_rate']}"
            f" contain={res['pollution_containment']}"
            f" Jaccard={res['final_jaccard']}"
            f" refused={res['refusals']} score={res['autonomy_score']}"
            f"   S={','.join(res['pattern_final'])}")
    scores = [v["autonomy_score"] for v in out.values()]
    return {"domains": out,
            "n_domains": len(out),
            "all_perfect": all(v["legit_accept_rate"] == 1.0
                               and v["pollution_containment"] == 1.0
                               and v["final_jaccard"] == 1.0 for v in out.values()),
            "mean_autonomy_score": round(float(np.mean(scores)), 4) if scores else None}
