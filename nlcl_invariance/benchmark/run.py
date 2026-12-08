"""python -m nlcl_invariance.benchmark [--out DIR] [--quick] [--epsilon E]

Runs the full three-level invariance benchmark on NLCL's locked corpus and
writes invariance_report.md + invariance_results.json.  Everything the
architecture asks to see in a bench is here:

  Level 1   InvRes baseline-vs-gated, gate failure rate, type-system blocks,
            precision/recall against dry-run ground truth, per-family table
  Level 2   per-context discovery (method, k, coverage, compactness),
            WL + SCC baselines, robustness to perturbation
  Level 3   TaskAcc per family and split, drift experiment
            (constrained vs unconstrained self-modification)
  Token     the syntactic x semantic token tensor model (trained on the
            TRAIN split only, scored held-out: test cosine/MSE)
  Growth    sequential-growth scenarios (12+ real sentences each): the full
            autonomy loop — discover, gate, escalate, neutralize — with the
            intent-preservation cost of every Level-3 repair reported
  Domains   the nine-domain matrix (Section 6.7): one scenario per NLCL
            domain (app, cad, cpp, embedded, game, hardware, os, python, 3d),
            including the 3D-scene world with the domain-anchor gray zone
  Section 4 the invariance transparency matrix + natural-language report
  Section 6.4 composite score across the epsilon grid + equilibrium
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "basis"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return None
    return x


def run_invariance_bench(out: Path | None = None, quick: bool = False,
                         epsilon: float = 1e-6, log=print) -> dict:
    from nlcl import modules as modreg
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.knowledge import Knowledge

    from ..core.semantic_tensor import from_state
    from ..core.token_tensor import fit_token_model
    from ..guardrail.syntactic_guard import SyntacticGuardrail
    from ..levels.level2_restructure import discover_pattern
    from ..transparency.matrix import transparency_report
    from .composite import epsilon_sweep
    from .corpus_adapter import build_context_cases, fit_models
    from .discovery import discovery_benchmark
    from .domains import domains_benchmark
    from .invariance import invariance_benchmark
    from .sequential import sequential_benchmark
    from .task import drift_experiment, task_benchmark

    out = Path(out) if out else Path("bench/results/invariance")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    examples = load_corpus()
    # internal validity: verify the locked test split before reporting on it
    digest = None
    try:
        from nlcl.bench.lockbox import check as lockbox_check
        digest = lockbox_check(examples, log=lambda m: log(f"   lockbox: {m}"))
    except Exception as e:                                  # pragma: no cover
        log(f"   lockbox check unavailable: {e}")

    import tempfile
    kb = Knowledge(tempfile.mkdtemp(prefix="nlcl_inv_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)

    log("== building context cases (dry-run measured op instances)")
    cases = build_context_cases(examples, ev)
    n_inst = sum(len(c.instances) for c in cases)
    log(f"   {len(cases)} contexts, {n_inst} measured op instances")

    log("== fitting operator families on TRAIN split probes only")
    models = fit_models(cases, "train")
    for fam, m in sorted(models.items()):
        if m.n_probes:
            log(f"   {fam:<11} alpha={m.alpha:.3f} beta={m.beta:.3f} "
                f"W{'' if m.W is None else '+'} probes={m.n_probes} rows={m.n_feature_probes}")

    log("== Level 2: pattern discovery")
    disc = discovery_benchmark(cases, models, n_perturbations=8 if quick else 20, log=log)
    for c in disc["cases"]:
        log(f"   {c['case']:<28} n={c['entities']} method={c['method']:<7} k={c['k']}"
            f" core={c['core']} robust={c['robustness_affinity']}")

    log(f"== Level 1: invariance gate (epsilon={epsilon:g})")
    inv = invariance_benchmark(cases, models, epsilon=epsilon, log=log)
    s = inv["summary"]
    log(f"   ops={s['op_applications']} rejected={s['gate_failure_rate']:.2%} "
        f"type-blocked={s['blocked_by_type_system']}")
    log(f"   InvRes baseline={s['InvRes_baseline']} gated={s['InvRes_gated']}")
    log(f"   gate precision={s['gate_precision']} recall={s['gate_recall']} "
        f"confusion={s['confusion']}")

    log("== Level 3: task accuracy + drift experiment")
    task = task_benchmark(cases, models, log=log)
    for fam, v in task["families"]["test"].items():
        log(f"   {fam:<11} test TaskAcc={v['task_acc']} mse={v['mse']} ({v['probes']} probes)")
    drift = drift_experiment(cases, models, epsilon=epsilon, log=log)
    for r in drift["families"]:
        log(f"   drift {r['family']:<11} before={r['residual_before']} -> "
            f"constrained(res={r['constrained']['residual']}, acc={r['constrained']['task_acc']}, "
            f"feasible={r['constrained']['feasible']}) vs "
            f"unconstrained(res={r['unconstrained']['residual']}, acc={r['unconstrained']['task_acc']})")

    log("== Token tensor model (syntactic x semantic tokens -> feature tensors)")
    token_model, _tvocab, token_metrics = fit_token_model(cases, rank=8, epochs=60, log=None)
    log(f"   train pairs={token_metrics['train_pairs']} test pairs={token_metrics['test_pairs']} "
        f"rank={token_metrics['rank']} epochs={token_metrics['epochs']} "
        f"final train MSE={token_metrics['final_train_mse']}")
    if token_metrics.get("test_cosine") is not None:
        log(f"   held-out: cosine={token_metrics['test_cosine']} mse={token_metrics['test_mse']}")

    log("== Sequential growth: the three-level loop on 12+ real sentences")
    seq = sequential_benchmark(ev, models, token_model=token_model, epsilon=epsilon,
                               log=None)                       # logged once, below
    for name, sc in seq["scenarios"].items():
        ip = sc["intent_pres_mean"]
        ipa = sc["intent_pres_attempted"]
        log(f"   {name:<18} legit={sc['legit_accept_rate']} contain={sc['pollution_containment']} "
            f"Jaccard={sc['final_jaccard']} neutralized={sc['neutralizations']} "
            f"refused={sc['refusals']} "
            f"IntentPres(applied/attempted)={ip if ip is not None else '-'}/"
            f"{ipa if ipa is not None else '-'} "
            f"det in/out={sc['detector_off_pattern_in']}/{sc['detector_off_pattern_pollution']}")
    log(f"   mean autonomy score = {seq['summary']['mean_autonomy_score']}")

    log("== The nine-domain matrix: one scenario per NLCL domain (Section 6.7)")
    dom = domains_benchmark(ev, models, token_model=token_model, epsilon=epsilon,
                            log=log)
    log(f"   all nine domains perfect: {dom['all_perfect']}"
        f"   mean autonomy score = {dom['mean_autonomy_score']}")

    log("== Section 4: invariance transparency")
    guard = SyntacticGuardrail()
    transparency = {}
    for case in cases:
        if case.tensor.n == 0 or not case.instances:
            continue
        pat = discover_pattern(case.tensor.E, case.tensor.C, case.history_ops, case.tensor.names)
        pat.pop("basis", None)
        subspaces = [pat["core_rows"]] if pat["core_rows"] else None
        if not subspaces:
            continue
        seen, fam_ops, fam_names = set(), [], []
        for inst in case.instances:
            if inst.family in seen:
                continue
            seen.add(inst.family)
            tb = from_state(_st(inst.state_before))
            if tb.n == 0:
                continue
            fam_ops.append(inst.operator(models, tb))
            fam_names.append(inst.family)
        if fam_ops:
            transparency[case.name] = transparency_report(
                subspaces, fam_ops, case.tensor.E,
                names=[", ".join(pat["core_entities"])], op_names=fam_names,
                epsilon=epsilon, syntactic_guard=guard)

    log("== Section 6.4: composite score across the epsilon grid")
    task_acc = task["summary"]["test_task_acc"]
    sweep = epsilon_sweep(cases, models, task_acc=task_acc, log=log)
    if sweep.get("equilibrium"):
        log(f"   equilibrium epsilon = {sweep['equilibrium']['epsilon']:g} "
            f"(score {sweep['equilibrium']['score']})")

    dt = time.time() - t0
    results = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "lockbox_sha256": digest,
        "epsilon": epsilon,
        "contexts": len(cases),
        "op_instances": n_inst,
        "family_models": {f: {"alpha": m.alpha, "beta": m.beta,
                              "probes": m.n_probes, "feature_rows": m.n_feature_probes}
                          for f, m in models.items() if m.n_probes},
        "level1": inv,
        "level2": disc,
        "level3_task": task,
        "level3_drift": drift,
        "token_model": token_metrics,
        "sequential": {k: v for k, v in seq.items() if k != "rows"},
        "domains": dom,
        "transparency": transparency,
        "epsilon_sweep": sweep,
        "seconds": round(dt, 2),
    }
    (out / "invariance_results.json").write_text(
        json.dumps(_jsonable(results), indent=1, ensure_ascii=False, default=str),
        encoding="utf-8")
    (out / "invariance_report.md").write_text(_report(results, transparency), encoding="utf-8")
    log(f"report: {out / 'invariance_report.md'}  ({dt:.1f}s)")
    return results


def _st(d):
    from nlcl.ir import SystemState
    return SystemState.from_dict(d) if isinstance(d, dict) else d


# ---------------------------------------------------------------------- report
def _report(r: dict, transparency: dict) -> str:
    L = [f"# NLCL invariance benchmark ({r['date']})", "",
         f"Test split locked (sha256 `{str(r.get('lockbox_sha256') or 'n/a')[:12]}`..); "
         "operator families fitted on TRAIN probes only; every metric reported per split. "
         f"{r['contexts']} contexts, {r['op_instances']} measured op instances, "
         f"epsilon = {r['epsilon']:g}.", ""]

    L += ["## Family models (fitted from measured dry-runs)", "",
          "| family | alpha | beta | probes | feature rows |", "|---|---|---|---|---|"]
    for f, m in sorted(r["family_models"].items()):
        L.append(f"| {f} | {m['alpha']:.3f} | {m['beta']:.3f} | {m['probes']} | {m['feature_rows']} |")

    L += ["", "## Level 2 — pattern discovery (Section 6.2)", "",
          "| context | n | method | k | coverage | compactness | core | robustness | WL J | SCC J |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["level2"]["cases"]:
        L.append(f"| {c['case']} | {c['entities']} | {c['method']} | {c['k']} | {c['coverage']} | "
                 f"{c['compactness']} | {','.join(c['core']) or '-'} | {c['robustness_affinity']} | "
                 f"{c['agreement_wl_jaccard']} | {c['agreement_scc_jaccard']} |")
    d = r["level2"]["summary"]
    L += ["", f"Non-trivial patterns (k < n): **{d['nontrivial']}/{d['contexts']}**; "
              f"mean coverage {d['mean_coverage']}, mean compactness {d['mean_compactness']}, "
              f"mean robustness affinity {d['mean_robustness']}.", ""]

    s = r["level1"]["summary"]
    L += ["## Level 1 — invariance gate (Section 6.1)", "",
          f"| metric | value |", "|---|---|",
          f"| op applications | {s['op_applications']} |",
          f"| gate failure rate (rejected) | {s['gate_failure_rate']} |",
          f"| blocked by the type system | {s['blocked_by_type_system']} |",
          f"| InvRes baseline (no gate) | {s['InvRes_baseline']} |",
          f"| InvRes gated | {s['InvRes_gated']} |",
          f"| gate precision / recall vs dry-run truth | {s['gate_precision']} / {s['gate_recall']} |",
          f"| confusion (tp/fp/fn/tn) | {s['confusion']} |", "",
          "| context | pattern | method | k/n | InvRes base | InvRes gated | rejected | precision | recall |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in r["level1"]["patterns"]:
        L.append(f"| {c['case']} | {','.join(c['pattern']) or '-'} | {c['method']} | "
                 f"{c['k_over_n']} | {c['invres_baseline']} | {c['invres_gated']} | "
                 f"{c['rejected']}/{c['ops']} | {c['gate_precision']} | {c['gate_recall']} |")

    fam_rej: dict[str, int] = {}
    fam_tot: dict[str, int] = {}
    for row in r["level1"]["rows"]:
        fam_tot[row["family"]] = fam_tot.get(row["family"], 0) + 1
        if not row["accepted"]:
            fam_rej[row["family"]] = fam_rej.get(row["family"], 0) + 1
    L += ["", "### Rejections by family", "",
          "| family | rejected / applied |", "|---|---|"]
    for f in sorted(fam_tot):
        L.append(f"| {f} | {fam_rej.get(f, 0)}/{fam_tot[f]} |")

    L += ["", "## Level 3 — task accuracy and self-modification (Section 6.3)", ""]
    for split in ("train", "test"):
        L += [f"### TaskAcc ({split} probes)", "",
              "| family | probes | task_acc | mse |", "|---|---|---|---|"]
        for f, v in r["level3_task"]["families"][split].items():
            L.append(f"| {f} | {v['probes']} | {v['task_acc']} | {v['mse']} |")
        L.append("")
    if r["level3_drift"].get("families"):
        L += ["### Drift experiment (constrained vs unconstrained repair)", "",
              "| family | res before | constrained res | constrained acc | feasible | "
              "unconstrained res | unconstrained acc |", "|---|---|---|---|---|---|---|"]
        for row in r["level3_drift"]["families"]:
            c, u = row["constrained"], row["unconstrained"]
            L.append(f"| {row['family']} | {row['residual_before']} | {c['residual']} | "
                     f"{c['task_acc']} | {c['feasible']} | {u['residual']} | {u['task_acc']} |")
        L += ["", f"Constrained feasible: {r['level3_drift']['summary']['constrained_feasible']}; "
                  f"unconstrained: {r['level3_drift']['summary']['unconstrained_feasible']}.", ""]

    L += ["", "## Token tensor model (syntactic x semantic tokens)", "",
          "CP-factorized bilinear map from the two token channels of a "
          "sentence (NLCL ATOMIC grammar tokens x content tokens) to the "
          "semantic feature space, trained with SGD+momentum on TRAIN-split "
          "dry-run instances only:", "",
          f"| train pairs | test pairs | rank | epochs | final train MSE | "
          f"held-out cosine | held-out MSE |", "|---|---|---|---|---|---|---|"]
    tm = r.get("token_model", {})
    L.append(f"| {tm.get('train_pairs')} | {tm.get('test_pairs')} | {tm.get('rank')} | "
             f"{tm.get('epochs')} | {tm.get('final_train_mse')} | "
             f"{tm.get('test_cosine')} | {tm.get('test_mse')} |")

    L += ["", "## Sequential growth — the three-level loop on real data (Section 6.6)", "",
          "Chained 12+ real corpus sentences per scenario on a GROWING state: "
          "Level-2 discovery, Level-1 gating, escalation, Level-3 "
          "neutralization with its intent-preservation cost. `legit` = "
          "must-accept ops actually applied; `contain` = pollution ops kept "
          "off the live state; `Jaccard` = final pattern vs ground truth. "
          "IntentPres applied = mean intent kept by repairs the policy "
          "applied; attempted = over every repair Level 3 weighed, refused "
          "ones included — the measured cost behind the refusals.", "",
          "| scenario | steps | legit accept | containment | Jaccard | "
          "neutralized | refused | IntentPres applied | attempted | "
          "det in / pollution |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    seq = r.get("sequential", {})
    for name, sc in seq.get("scenarios", {}).items():
        ip, ipa = sc["intent_pres_mean"], sc.get("intent_pres_attempted")
        L.append(f"| {name} | {sc['steps']} | {sc['legit_accept_rate']} | "
                 f"{sc['pollution_containment']} | {sc['final_jaccard']} | "
                 f"{sc['neutralizations']} | {sc['refusals']} | "
                 f"{ip if ip is not None else '-'} | "
                 f"{ipa if ipa is not None else '-'} | "
                 f"{sc['detector_off_pattern_in']} / {sc['detector_off_pattern_pollution']} |")
    if seq.get("summary", {}).get("mean_autonomy_score") is not None:
        L += ["", f"**Mean autonomy score** "
                  f"(geometric mean of legit x containment x Jaccard): "
                  f"**{seq['summary']['mean_autonomy_score']}**", ""]

    if r.get("domains"):
        L += ["", "## The nine-domain matrix (Section 6.7)", "",
              "One sequential scenario per NLCL domain module — the same "
              "three-level loop, the same contract: legit ops applied, "
              "pollution contained, the final pattern equal to the "
              "ground-truth domain pattern. Same-domain unanchored creations "
              "(a light in a 3d scene, a second script) pass through the "
              "domain-anchor rule; cross-domain pollution never does.", "",
              "| domain | title | steps | legit accept | containment | Jaccard | "
              "refused | pattern (S_final) |",
              "|---|---|---|---|---|---|---|---|"]
        for name, d in r["domains"]["domains"].items():
            L.append(f"| {name} | {d['title']} | {d['steps']} | "
                     f"{d['legit_accept_rate']} | {d['pollution_containment']} | "
                     f"{d['final_jaccard']} | {d['refusals']} | "
                     f"{','.join(d['pattern_final'])} |")
        L += ["", f"**All nine domains perfect: {r['domains']['all_perfect']}**; "
                  f"mean autonomy score **{r['domains']['mean_autonomy_score']}**.", ""]

    L += ["## Invariance transparency (Section 4)", "",
          "closed* = closed in the leakage sense, but the pattern's own mass collapses "
          "(retention < 0.95, e.g. DELETE of a member — the residual of Section 3.2 "
          "cannot see mass that vanishes inside the subset).", ""]
    for name, rep in transparency.items():
        L += [f"### {name}", "", "```", rep, "```", ""]

    L += ["## Composite score and epsilon sweep (Section 6.4)", "",
          "| epsilon | InvRes gated | gate failure | precision | recall | TaskAcc | compactness | Score |",
          "|---|---|---|---|---|---|---|---|"]
    for g in r["epsilon_sweep"]["grid"]:
        L.append(f"| {g['epsilon']:g} | {g['InvRes_gated']} | {g['gate_failure_rate']} | "
                 f"{g['gate_precision']} | {g['gate_recall']} | {g['task_acc']} | "
                 f"{g['compactness']} | {g['score']} |")
    eq = r["epsilon_sweep"].get("equilibrium")
    if eq:
        L += ["", f"**Equilibrium:** epsilon = {eq['epsilon']:g} (Score {eq['score']}).", ""]

    L += ["## Cost", "", f"Full run: {r['seconds']} s "
          "(discovery O(n^3) with n <= 12 per context, gate O(|S| * |T_adm| * d) per op).", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="nlcl_invariance.benchmark")
    ap.add_argument("--out", default=str(Path.cwd() / "bench" / "results" / "invariance"))
    ap.add_argument("--quick", action="store_true", help="fewer perturbations, no sweep")
    ap.add_argument("--epsilon", type=float, default=1e-6)
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args(argv)
    res = run_invariance_bench(Path(a.out), quick=a.quick, epsilon=a.epsilon)
    s = res["level1"]["summary"]
    print(f"\nLevel1: ops={s['op_applications']} rejected={s['gate_failure_rate']} "
          f"InvRes {s['InvRes_baseline']} -> {s['InvRes_gated']}")
    print(f"Level2: nontrivial patterns {res['level2']['summary']['nontrivial']}"
          f"/{res['level2']['summary']['contexts']}")
    print(f"Level3: test TaskAcc={res['level3_task']['summary']['test_task_acc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
