# The three-level autonomy layer (nlcl_invariance)

An additive research package implementing the *Three-Level Autonomy
Architecture for NLCL based on Semantic and Syntactic Tensor Tokens* on top
of the existing NLCL prototype.  The symbolic core is **not** rewritten: the
layer only instruments it.

```
Level 1  self_maintaining_gate   (levels/level1_gate.py)   runtime gate
Level 2  self_restructure        (levels/level2_restructure.py)
         + krylov_subspace       ordered Schur + Krylov discovery
Level 3  self_modify_operator    (levels/level3_modify.py)
         + neutralize_operator   projected-gradient self-modification
                                 + Level-3 repair with intent-preservation
Token    TokenTensorModel        (core/token_tensor.py)
                                 syntactic x semantic token tensors, SGD-trained
```

## Run it

```bash
python -m nlcl invariance                     # full benchmark (also part of python -m nlcl.bench)
python -m nlcl --autonomy                     # the MAIN nlcl session (REPL / script / -c) with the
                                              # three-level gate on every state-changing op:
                                              # native nlcl output + one [autonomy] verdict line
                                              # per op; ':pattern'/':metrics' inspect the live S
python -m nlcl --autonomy game.nl              # same, on a script file (line by line)
python -m nlcl invariance autonomy            # the scripted adversarial-world showcase (13
                                              # fixed sentences, deterministic, the same
                                              # scenario the bench scores)
python -m nlcl invariance autonomy --all      # every scripted scenario (esp32-iot,
                                              # game-growth, adversarial-world)
python -m nlcl invariance autonomy -i         # the LIVE loop: YOU type NLCL sentences,
                                              # the three levels decide each one; the
                                              # world grows only through accepted ops.
                                              # ":help" inside lists :state :pattern
                                              # :metrics :history :reset :seed :quit
python -m nlcl invariance autonomy -i --seed adversarial-world
                                              # live, on an inherited world (a python
                                              # service pre-exists outside the pattern)
python -m nlcl_invariance selftest            # three-level self-check
python -m nlcl invariance discover | gate     # small demos on a real IR
python -m unittest discover -s nlcl_invariance/tests -t .
```

Writes `bench/results/invariance/invariance_report.md` and
`invariance_results.json`.  The main benchmark (`python -m nlcl.bench`)
embeds a summary section ("Invariance") in its own report.

## How it maps onto NLCL

| Architecture | Implementation |
|---|---|
| §2.1 E, C tensors | `core/semantic_tensor.py` — deterministic feature vocabulary (domain/kind/props/behavior triggers/link degrees), adjacency from `CONNECT` links |
| §2.1-E token tensors | `core/token_tensor.py` — two channels per sentence (NLCL ATOMIC grammar tokens x content tokens), CP-factorized bilinear map to the feature space, SGD+momentum on TRAIN instances; `off_pattern()` is the before-the-op input detector, `intent_vector()` the compact intent signature |
| §2.2 linear operators T_op = M_op E + b_op | `core/operators.py` — row view (alpha/beta structure) + feature view (W, b ridge fit, Koopman/DMD-style), both fitted from **measured dry-runs** of the real interpreter (train split only) |
| §2.2 anchored growth | `levels/level1_gate.py` — a CREATE whose parent row lies in S is born inside the pattern (zero creation leakage by the anchor proof) |
| §2.3/2.4 V_Y roles, T (x) Pi | `guardrail/` — 5-role type system, `permits()` check, `combined_operator` Kronecker form |
| §3.2 res_S gate | `levels/level1_gate.py` — exact residual + creation-leakage extension, the cosine rule for non-anchored CREATE (threshold 0.45 in the measured gap: foreign <= 0.290 vs in-pattern >= 0.552), the **domain-anchor rule (v2.6)**: a creation sharing the pattern's `dom:*` feature only needs to clear the measured foreign ceiling 0.29 (the gray zone is same-domain novelty — a light in a 3d scene at 0.32 — never cross-domain pollution), the cascade-aware retention floor (a DELETE carries every row it removes, children included) and the growth budget (k_max/g_max, S_next) |
| §3.3 Schur + Krylov | `levels/level2_restructure.py` — `scipy.linalg.schur(sort=...)` (normalized by Frobenius norm, criterion applied on the original scale) + Arnoldi-style Krylov from the most influential core token |
| §3.4 constrained self-modification | `levels/level3_modify.py` — the constraint set {M : (I-P)M P = 0} is a linear subspace, so the Euclidean projection (zero the S-bar x S coupling blocks) is exact |
| §3.4-E neutralization cost | `levels/level3_modify.py` — `neutralize_operator` repairs a REJECTED op by projection; `intent_preservation(op_before, op_after, E)` = cos of the effect deltas measures how much intent survives the repair; the INTENT_FLOOR policy (0.5) applies a repair only when the intent survives it, otherwise the system refuses and says so |
| §4 transparency matrix | `transparency/matrix.py` — closed / BROKEN / blocked (+ `closed*` retention annotation) |
| §6 benchmarks | `benchmark/` — InvRes baseline-vs-gated, gate failure rate, precision/recall vs dry-run ground truth, coverage/compactness/robustness with WL + SCC baselines, TaskAcc per split, drift experiment, composite score over the epsilon grid, token-model held-out scores, sequential growth |
| §6.6 sequential growth | `benchmark/sequential.py` — 12+ chained real sentences per scenario on a GROWING state: discover -> gate -> escalate -> neutralize, with the intent-preservation cost of every repair; four scenarios (esp32-iot, game-growth, adversarial-world, scene3d — the 3D scene with the domain-anchor gray zone and the cascade member delete) |
| §6.7 nine-domain matrix | `benchmark/domains.py` — one sequential scenario per NLCL domain module (app, cad, cpp, embedded, game, hardware, os, python, 3d), each seeded with a foreign entity so the non-member paths are exercisable; all nine close at legit accept 1.0, containment 1.0, Jaccard 1.0 |
| live autonomy loop | `interactive.py` — `AutonomyREPL` drives the SAME `SequentialController` one line at a time (`start()` + `handle_line()`), so the interactive experience is the benchmarked behavior, not a parallel demo; every verdict line shows the family, the gate residual, the cosine/IntentPres/detector numbers and the note (`refused_repair`, `not_repairable`, ...) |
| gate inside the main session | `integration.py` — `AutonomyGate.attach(session)` binds the controller to the USER's own `nlcl.runtime.Session` (`python -m nlcl --autonomy`): accepted ops print their native nlcl effect lines plus one `[autonomy] ACCEPT/REFUSE/NEUTRAL/BLOCK` verdict; meta ops (SHOW/BUILD/RUN/UNDO/DEFINE), shell sentences and `:` commands fall through to native handling — the gate protects the pattern, not the whole terminal |

Internal validity: the corpus lockbox is verified before every run, family
models are fitted on TRAIN probes only, the Level-2 cycle operator is built
from context sentences + TRAIN ops only, and the token model never sees the
test split.

## Reading the results (2026-12-08 run)

* **Level 1** — 200 op applications, 10 rejections (5.0%), confusion
  **tp=10 fp=0 fn=0 tn=190: precision 1.0, recall 1.0** against dry-run
  ground truth — every rejection is a true structural break, every true
  break is caught, and no legitimate op is refused.  InvRes stays 0.0 gated.
  The v1.0 false-accept (singleton patterns letting foreign CREATEs through
  the leakage residual) is closed by the anchored-growth proof + cosine rule;
  the v1.0 false-accept on DELETE is closed by the retention floor.
* **Level 2** — 6/15 contexts yield a separable pattern; the coupled pair
  `{temp, monitor}` (k=2 of n=4) is discovered by Krylov from the sensor core
  token, exactly the sensor-to-dashboard data path.  Mean robustness affinity
  0.987 under link/property perturbation; WL agreement 0.933, SCC 0.967.
* **Level 3** — test TaskAcc 0.753; drifted operators (refit on another
  domain + an over-generalized hub rule) violate invariance (residual
  0.85-1.59); projected repair restores feasibility exactly at zero
  task-accuracy cost, while unconstrained repair keeps violating — the
  constraint is free here but the drift is invisible to task metrics, which
  is why the invariance plane must exist separately (§8.2's trade-off,
  empirically).
* **Token model** — 94 TRAIN pairs, held-out on 125 TEST pairs: cosine
  0.770, MSE 0.041.  The input detector separates in-pattern sentences
  (off-pattern 0.059-0.149) from pollution (up to 0.68 for a foreign-parent
  creation) before any op is built.
* **Sequential growth** — four scenarios of 12/12/13/12 real sentences (esp32-iot,
  game-growth, adversarial-world, scene3d), each scoring a perfect autonomy
  score 1.0: legit accept 1.0, pollution containment 1.0, final Jaccard 1.0
  (S equals the ground-truth pattern, grown through anchored +
  cosine/domain-accepted creations only).  The neutralization cost is measured
  on every repair Level 3 weighs: the cross-connect keeps 0.4875 of its intent
  under repair in the adversarial world (< the 0.5 floor, refused) and 0.6334
  in the 3D scene (>= floor, neutralized at matrix level only); foreign
  creations 0.0 — so the policy refuses them (`refused_repair` /
  `not_repairable`) instead of silently applying hollowed-out ops.  The member
  DELETE is refused; the renamed member survives.
* **Nine-domain matrix (v2.6)** — all nine NLCL domain modules (app, cad, cpp,
  embedded, game, hardware, os, python, 3d) pass the same contract: legit
  accept 1.0, pollution containment 1.0, Jaccard 1.0, mean autonomy score 1.0.
  The 3D-scene case drove the two v2.6 gate rules: `create a light called sun`
  (unanchored, same domain, cos 0.32 in the gray zone) joins the pattern
  through the domain anchor, and `delete world` (which cascades to the scene's
  children) is refused because the cascade-aware retention floor sees the full
  mass loss (0.63, not the 0.951 the direct row alone would suggest).
* **Composite** — equilibrium epsilon = 10 (Score 0.7812); the score is flat
  across the grid because the gate's decisions are exact at every epsilon.

Dependencies: numpy, scipy (networkx optional, for the SCC baseline).
