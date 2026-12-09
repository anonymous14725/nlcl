"""Small runnable demos / self-tests for the three levels (used by __main__)."""
from __future__ import annotations

import sys


class _Tensor:
    """Minimal tensor double carrying only per-row roles (for the guardrail)."""

    def __init__(self, roles):
        self.roles = [frozenset(r) for r in roles]

    def roles_of(self, rows):
        out = set()
        for i in rows:
            out |= set(self.roles[i])
        return frozenset(out)


def _sample_case():
    """A small real corpus context (BOARD + dashboard) with a CONNECT op."""
    from nlcl.runtime import Session
    from nlcl.autonomy.core.semantic_tensor import from_state

    s = Session("demo", backend="off")
    s.interactive, s.auto_yes = False, True
    for ln in ("add an esp32 called board",
               "add a temperature sensor called temp to board",
               "create a python dashboard called monitor",
               "connect temp to monitor via http sending temperature every 2 seconds"):
        s.handle(ln)
    tensor = from_state(s.state)
    return s, tensor


def gate_demo(argv=None) -> int:
    from nlcl.autonomy.core.operators import SemanticOperator
    from nlcl.autonomy.core.semantic_tensor import from_state
    from nlcl.autonomy.guardrail.syntactic_guard import SyntacticGuardrail
    from nlcl.autonomy.levels.level1_gate import self_maintaining_gate
    from nlcl.autonomy.levels.level2_restructure import discover_pattern

    s, tensor = _sample_case()
    print(f"state: {', '.join(tensor.names)}   E: {tensor.E.shape}")
    rows = {name: tensor.ids.index([e.id for e in s.state.entities.values()
                                     if e.name == name][0])
            for name in ("board", "temp", "monitor")}
    # the context's own history (the CONNECT) drives Level-2 discovery
    hist = SemanticOperator(name="CONNECT", targets=[rows["temp"], rows["monitor"]],
                            coupling=[(rows["temp"], rows["monitor"]),
                                      (rows["monitor"], rows["temp"])], alpha=1.0, beta=0.5)
    pat = discover_pattern(tensor.E, tensor.C, [hist], tensor.names)
    pat.pop("basis", None)
    print(f"discovered pattern: {pat['core_entities']} (method={pat['method']}, k={pat['k']})")
    S = pat["core_rows"]
    guard = SyntacticGuardrail()
    roles = frozenset({"subject", "object", "connection"})
    # a CONNECT wholly inside the pattern vs one pulling pattern mass to board
    inside = SemanticOperator(name="CONNECT", targets=[rows["temp"], rows["monitor"]],
                              coupling=[(rows["temp"], rows["monitor"]),
                                        (rows["monitor"], rows["temp"])],
                              alpha=1.0, beta=0.5, tensor_ref=tensor, roles=roles)
    crossing = SemanticOperator(name="CONNECT", targets=[rows["board"]],
                               coupling=[(rows["board"], rows["temp"])],
                               alpha=1.0, beta=0.5, tensor_ref=tensor, roles=roles)
    for label, op in (("connect temp-monitor (inside pattern)", inside),
                      ("connect board-temp (mass leaves pattern)", crossing)):
        ok, info = self_maintaining_gate(tensor.E, S, [op], guard, 1e-6)
        print(f"gate [{label}]: accepted={ok} residual={info['residual']:.6f} "
              f"reason={info['reason']}")
    return 0


def discover_demo(argv=None) -> int:
    from nlcl.autonomy.core.operators import SemanticOperator
    from nlcl.autonomy.levels.level2_restructure import discover_pattern

    s, tensor = _sample_case()
    print(f"state: {', '.join(tensor.names)}")
    ti = tensor.names.index("temp")
    mi = tensor.names.index("monitor")
    hist = SemanticOperator(name="CONNECT", targets=[ti, mi],
                            coupling=[(ti, mi), (mi, ti)], alpha=1.0, beta=0.5)
    pat = discover_pattern(tensor.E, tensor.C, [hist], tensor.names)
    pat.pop("basis", None)
    print(f"pattern: {pat['core_entities']} method={pat['method']} k={pat['k']} "
          f"residual={pat['residual']:.2e}")
    print(f"rearrangement (pattern first): {[tensor.names[i] for i in pat['rearrangement']]}")
    return 0


def selftest(argv=None) -> int:
    from nlcl.autonomy.core.operators import SemanticOperator
    from nlcl.autonomy.guardrail.syntactic_guard import SyntacticGuardrail
    from nlcl.autonomy.levels.level1_gate import self_maintaining_gate
    from nlcl.autonomy.levels.level2_restructure import self_restructure, krylov_subspace

    import numpy as np
    rng = np.random.default_rng(0)
    # block-diagonal cycle operator: stable block + unstable block
    A = rng.standard_normal((2, 2)) * 0.3
    B = rng.standard_normal((2, 2)) * 3.0
    T = np.zeros((4, 4))
    T[:2, :2], T[2:, 2:] = A, B
    U, res = self_restructure(np.eye(4), np.zeros((4, 4)), [T])
    assert U is not None and U.shape[1] == 2 and res < 1e-6, (U, res)
    print(f"level2 self_restructure: k=2 residual={res:.1e}  OK")
    Q, kres = krylov_subspace(T, np.array([1.0, 0, 0, 0]))
    assert Q.shape[1] == 2, Q.shape
    print(f"level2 krylov: k={Q.shape[1]} residual={kres:.1e}  OK")

    E = np.eye(3)
    tensor = _Tensor([{"subject", "property", "behavior"},
                      {"subject", "object", "connection"},
                      {"subject"}])
    inside = SemanticOperator(name="SET", targets=[0], alpha=0.9, tensor_ref=tensor)
    # row 2 (outside S={0,1}) receives beta-mass from row 1 (inside S)
    cross = SemanticOperator(name="CONNECT", targets=[1], coupling=[(2, 1)], beta=0.5,
                             tensor_ref=tensor)
    guard = SyntacticGuardrail()
    ok, _ = self_maintaining_gate(E, [0, 1], [inside], guard, 1e-6)
    assert ok
    ok2, info2 = self_maintaining_gate(E, [0, 1], [cross], guard, 1e-6)
    assert not ok2 and info2["residual"] > 0, (ok2, info2)
    print(f"level1 gate: accepts closed op, rejects leaking op "
          f"(residual={info2['residual']:.3f})  OK")

    from nlcl.autonomy.levels.level3_modify import (OpParams, invariant_residual_with_params,
                                                      project_onto_invariance_constraint,
                                                      build_operator)
    theta = OpParams(alpha=1.0, beta=0.5, coupling=[(2, 0)], E=np.eye(3), name="CONNECT")
    assert invariant_residual_with_params(theta, [0]) > 0
    proj = project_onto_invariance_constraint(theta, [0])
    assert invariant_residual_with_params(proj, [0]) < 1e-9
    print("level3 projection: restores feasibility exactly  OK")
    print("selftest: all levels OK")
    return 0


def _print_scripted(res) -> None:
    """The scripted-scenario table + summary (shared by every showcase mode)."""
    w = 52
    print(f"{'step sentence':<{w}} {'label':<30} {'path':<11} {'|S|':>3} {'cos':>5} "
          f"{'ipres':>6} {'det':>5}")
    print("-" * (w + 66))
    for r in res["rows"]:
        for ln in r.get("research") or []:
            print(f"     {ln.strip()}")
        cos = f"{r['create_cos']:.2f}" if r["create_cos"] is not None else "  - "
        ip = f"{r['intent_pres']:.2f}" if r["intent_pres"] is not None else "   - "
        det = f"{r['off_pattern']:.2f}" if r["off_pattern"] is not None else "  - "
        print(f"[{r['step']:>2}] {r['sentence'][:w-4]:<{w-4}} {r['label']:<30} {r['path']:<11} "
              f"{r['k']:>3} {cos:>5} {ip:>6} {det:>5}"
              + (f"   << {r['note']}" if r["note"] else ""))
    print()
    print(f"pattern (S_final) : {', '.join(res['pattern_final'])}")
    print(f"ground truth      : {', '.join(res['ground_truth'])}")
    print(f"Jaccard           : {res['final_jaccard']}")
    print(f"legit accepted    : {res['legit_accept_rate']}")
    print(f"pollution contained: {res['pollution_containment']}")
    print(f"neutralizations   : {res['neutralizations']}   refused repairs: {res['refusals']}")
    if res.get("growth"):
        g = res["growth"]
        print(f"rule growth       : {g['events']} web-research event(s) — words "
              f"learned through the gate: {', '.join(g['words'])}")
    print(f"autonomy score    : {res['autonomy_score']}")


def autonomy_demo(argv=None) -> int:
    """python -m nlcl invariance autonomy — the three-level autonomy experience.

    no flags : the scripted adversarial-world showcase (13 sentences, fixed
               and deterministic — a repeatable benchmark scenario, the same
               one the invariance bench reports)
    --all / --scenario NAME : the other scripted scenarios (esp32-iot,
               game-growth), each with its own summary
    -i / --interactive [--seed NAME] : the LIVE loop — you type NLCL
               sentences, the three levels decide, the world grows only
               through accepted ops (":help" inside lists the commands)
    """
    import argparse
    import tempfile

    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus

    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.benchmark.sequential import SCENARIOS, SequentialController
    from nlcl.autonomy.core.token_tensor import fit_token_model

    p = argparse.ArgumentParser(
        prog="python -m nlcl invariance autonomy",
        description="the three-level autonomy experience (scripted or live)")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="live loop: type your own NLCL sentences, the three "
                        "levels decide each one")
    p.add_argument("-s", "--scenario", metavar="NAME", default=None,
                   help="run one scripted scenario: "
                        + "|".join(sc["name"] for sc in SCENARIOS))
    p.add_argument("--all", action="store_true",
                   help="run every scripted scenario (default: adversarial-world)")
    p.add_argument("--list", action="store_true",
                   help="list the scripted scenarios and exit")
    p.add_argument("--seed", metavar="NAME", default=None,
                   help="interactive only: start from an inherited world")
    args = p.parse_args(list(argv) if argv is not None else [])

    if args.list:
        for sc in SCENARIOS:
            seed = f"   seed: {sc['seed'][0][:58]}..." if sc["seed"] else ""
            print(f"   {sc['name']:<18} {len(sc['steps'])} steps   {sc['blurb']}{seed}")
        return 0

    print("== loading the locked corpus and fitting operator families (train split)")
    examples = load_corpus()
    kb = Knowledge(tempfile.mkdtemp(prefix="auto_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")

    print("== training the token tensor model (syntactic x semantic -> features)")
    model, _vocab, metrics = fit_token_model(cases, rank=8, epochs=60)
    print(f"   train pairs={metrics['train_pairs']}  held-out: "
          f"cos={metrics.get('test_cosine')} mse={metrics.get('test_mse')}")

    if args.interactive or args.seed:
        from nlcl.autonomy.interactive import SEED_BY_NAME, AutonomyREPL
        seed = None
        if args.seed:
            if args.seed not in SEED_BY_NAME:
                print(f"? unknown seed '{args.seed}' — choose one of: "
                      f"{', '.join(SEED_BY_NAME)}")
                return 2
            seed = list(SEED_BY_NAME[args.seed])
        return AutonomyREPL(ev, models, token_model=model, seed=seed,
                            examples=examples, metrics=metrics).run()

    names = {sc["name"] for sc in SCENARIOS}
    if args.scenario is not None and args.scenario not in names:
        print(f"? unknown scenario '{args.scenario}' — choose one of: "
              f"{', '.join(sorted(names))}  (or --all)")
        return 2
    chosen = SCENARIOS if args.all else [next(sc for sc in SCENARIOS
                                               if sc["name"] == (args.scenario
                                                                 or "adversarial-world"))]
    for sc in chosen:
        print(f"\n== scenario: {sc['name']} ({sc['blurb']})")
        print("   every sentence is a real corpus gold (or valid NLCL over real entities)\n")
        ctrl = SequentialController(ev, models, token_model=model)
        if sc.get("growth"):
            # open-world: offline researcher (deterministic showcase), a
            # throwaway ledger — the scripted demo never touches the network
            from pathlib import Path
            from nlcl.autonomy.webresearch import attach_growth
            attach_growth(ctrl, offline=True, out=None,
                          ledger_path=Path(tempfile.mkdtemp(prefix="growth_"))
                          / "ledger.json").boot(examples, metrics)
        _print_scripted(ctrl.run(sc["steps"], seed=sc["seed"]))
    return 0
