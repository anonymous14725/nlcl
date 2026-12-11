# The three-level autonomy layer (`nlcl.autonomy`)

The three-level autonomy architecture — *Three-Level Autonomy Architecture for
NLCL based on Semantic and Syntactic Tensor Tokens* — is built into the `nlcl`
package itself (`nlcl/autonomy/`).  There is no separate add-on to install or
invoke: `python -m nlcl` boots it live.  The symbolic core is **not** rewritten:
the layer only instruments it.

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
python -m nlcl                              # LIVE session: the three-level gate is the default
python -m nlcl script.nl                    # a plain script (no gate, fast)
python -m nlcl --autonomy script.nl         # the same script, gated line by line
python -m nlcl --no-autonomy                # the plain REPL without the gate
python -m nlcl invariance                   # full benchmark (also part of python -m nlcl.bench)
python -m nlcl invariance autonomy          # the scripted adversarial-world showcase (13
                                             # fixed sentences, deterministic, the same
                                             # scenario the bench scores)
python -m nlcl invariance autonomy --all   # every scripted scenario (esp32-iot,
                                             # game-growth, adversarial-world,
                                             # scene3d, open-world)
python -m nlcl invariance autonomy --scenario open-world
                                             # words the corpus has never seen
                                             # (quadcopter, originate): researched,
                                             # learned through the gate, deterministic
python -m nlcl invariance autonomy -i      # the LIVE loop on an inherited world:
                                             # YOU type NLCL sentences, the three levels
                                             # decide each one; the world grows only
                                             # through accepted ops.
                                             # ":help" inside lists :state :pattern
                                             # :metrics :history :growth :lookup
                                             # :forget :research :reset :seed :quit
python -m nlcl invariance autonomy -i --seed adversarial-world
                                             # live, on an inherited world (a python
                                             # service pre-exists outside the pattern)
python -m nlcl invariance selftest          # three-level self-check
python -m nlcl invariance discover | gate   # small demos on a real IR
python -m unittest discover -s nlcl/autonomy/tests -t .
```

The interactive `python -m nlcl` session prints one `[autonomy]` verdict line
per state-changing op next to the native nlcl output.  `:pattern`, `:metrics`,
`:history`, `:growth`, `:lookup <word>`, `:research on|off` and `:forget <word>`
inspect the live pattern and the learned words.

Open-world growth: inside the live session (and `--autonomy` scripts) a sentence
with a word the locked rules have never seen is **researched on the open web**
and the rules grow **through the invariance gates**.  The research ladder is
broad on purpose — Free Dictionary API, Wiktionary, Wikipedia, Datamuse,
DuckDuckGo Instant Answers, Wikipedia/Wiktionary search, DuckDuckGo HTML and
Bing — with headword variants (singular/plural) and two-word compound windows,
so user words that are not dictionary headwords still come home with evidence.
`NLCL_GROWTH_OFFLINE=1` forces the baked-in cache of real fetched definitions.
Try `create a quadcopter called scout` or `create a smartwatch called wrist1`;
`:growth` lists what was learned, `:lookup <word>` researches explicitly,
`:forget <word>` removes a word again.  Learned words persist in
`~/.nlcl/growth.json` (`NLCL_GROWTH_FILE` relocates it) and are replayed —
rows, kinds and synthesized corpus pairs — on every boot.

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
| §6.6 sequential growth | `benchmark/sequential.py` — 12+ chained real sentences per scenario on a GROWING state: discover -> gate -> escalate -> neutralize, with the intent-preservation cost of every repair; five scenarios (esp32-iot, game-growth, adversarial-world, scene3d, open-world) |
| §6.7 nine-domain matrix | `benchmark/domains.py` — one sequential scenario per NLCL domain module (app, cad, cpp, embedded, game, hardware, os, python, 3d), each seeded with a foreign entity so the non-member paths are exercisable; all nine close at legit accept 1.0, containment 1.0, Jaccard 1.0 |
| live autonomy loop | `interactive.py` — `AutonomyREPL` drives the SAME `SequentialController` one line at a time (`start()` + `handle_line()`), so the interactive experience is the benchmarked behavior, not a parallel demo; every verdict line shows the family, the gate residual, the cosine/IntentPres/detector numbers and the note (`refused_repair`, `not_repairable`, ...) |
| gate inside the main session | `integration.py` — `AutonomyGate.attach(session)` binds the controller to the USER's own `nlcl.runtime.Session` (`python -m nlcl --autonomy`): accepted ops print their native nlcl effect lines plus one `[autonomy] ACCEPT/REFUSE/NEUTRAL/BLOCK` verdict; meta ops (SHOW/BUILD/RUN/UNDO/DEFINE), shell sentences and `:` commands fall through to native handling — the gate protects the pattern, not the whole terminal |
| open-world rule growth (v2.8) | `webresearch.py` — unknown kind words / unknown content words / unparsable sentences go to a research hook: `WebResearcher` climbs a broad open-web ladder (dictionaryapi.dev -> wiktionary -> wikipedia -> datamuse -> duckduckgo -> wikipedia/wiktionary search -> duckduckgo html -> bing, with headword variants and compound windows; baked-in offline cache of real fetched definitions), `propose_growth` maps the definitions to a rule proposal (noun -> new kind of the best-matching domain; verb -> rewrite onto the ATOMIC action; adjective -> color word), and `RuleGrowth` commits it **through four growth gates**: G1 anchor replay (a fixed anchor scenario must keep identical verdicts under the rebuilt stack), G2 model integrity (held-out cosine may not drop more than 0.02), G3 locked rules (no row may rewrite a word the locked stack knows), G4 utility (the grown rules must parse the trigger sentence — otherwise full rollback); committed words persist in a growth ledger (`~/.nlcl/growth.json`) replayed on every boot, and the live session re-interprets the sentence on the rebuilt stack |
| autonomous research loop (v3.1) | `research/` — the 4-ring ARL wraps the v2.8 growth: **Ring 1** `planner.py` (POS hypotheses from morphology + sentence context + remembered failures; metacognitive source routing; query expansion; API budget), **Ring 2** `retriever.py` (the L1-L4 tier matrix with concurrent asks, autonomous failover and the deep-fetch mandate — snippets are never evidence), **Ring 3** `distiller.py` (E1-E4 evidence grading, vector conflict resolution against live domain centroids, POS verdict), **Ring 4** `reflexive_loop.py` (gate-failure diagnosis: wrong POS -> re-plan, aggressive mapping -> parse-level downgrade, locked rule -> abort); `orchestrator.py` runs the rings around every unknown word and commits only what the gates accept, tested on a **ShadowStack** (a snapshot of grown rows, kinds, rewrites, models and metrics — a refused growth never touches the live session); `metacognition.py` keeps `~/.nlcl/meta_memory.json` (learned per-bucket source reliability, failed hypotheses, negative samples with TTL — 3 strikes and research skips the word for a day) and `ResearchLog` writes the full audit trail to `~/.nlcl/research_log.jsonl` (`:audit <word>` replays it); noun-position words are never rewritten by learned verb rows (`RewriteTable` guards the determiner position) |
| parallel tensor-buffer architecture (v4.0) | `v4/` — the input becomes a FLOW OF TENSOR STATES and the thinking PARALLEL: **TBSM** `tensor_buffer.py` (overlapping token windows as rank-3 buffers `D_s x D_m x E`; buffer-to-buffer `einsum` contraction with a corpus-fitted transition operator kept spectrally a contraction; OOV localized to the EXACT window; per-buffer energies; trajectory residual vs the pattern subspace S), **PRO** `parallel_orchestrator.py` (the Parallel Reasoning Orchestrator: one branch per POS hypothesis, retrieval + distillation run concurrently in a bounded pool; unsupported branches pruned with the honest reason — 'the sources have no verb sense of this word'; the winning branch commits through the SAME shadow-stack G1-G4 gates — parallel thinking, never parallel safety; the `low` hardware profile collapses to the sequential v3.1 loop), **DSE** `domain_synthesizer.py` (the Domain Synthesis Engine: researches a domain's code, parses the Python ASTs in a parallel pool, extracts classes/attrs/methods, keeps patterns seen in >= 2 files, gates on core replay + own-probe, registers a brand-new DomainModule and persists the blueprint for replay), **HW** `hardware.py` (the hardware profiler: detects CPU cores/RAM/GPU, derives the capability tier low/mid/high/max and SELF-TUNES the stack — research workers, deep-fetch pages, token rank, refit epochs, buffer window, network wall budget; `NLCL_PROFILE`/`--profile`/`:profile` pin it, `:hw` shows it) — live commands `:hw :profile :buffer :think :synthesize` inside `python -m nlcl` |

Internal validity: the corpus lockbox is verified before every run, family
models are fitted on TRAIN probes only, the Level-2 cycle operator is built
from context sentences + TRAIN ops only, and the token model never sees the
test split.

## Reading the results (2026-12-08 run)

* **v2.9 — merged and LIVE by default** — the autonomy layer moved INTO the
  `nlcl` package (`nlcl/autonomy/`); there is no separate add-on anymore.
  `python -m nlcl` boots the live three-level gate in the interactive session
  (scripts and `-c` stay plain; `--autonomy` opts a script in,
  `--no-autonomy` opts the REPL out).  The web research ladder grew from 3
  sources to 9 (dictionaryapi, wiktionary, wikipedia, datamuse, duckduckgo
  instant answers, wikipedia search, wiktionary search, duckduckgo html,
  bing) with headword variants and two-word compound windows, the research
  trigger now covers unknown verbs/adjectives/compounds even when the
  sentence happens to parse, and growth proposals are far harder to fool:
  per-part-of-speech token pools, deduped scoring, a strong-synonym-only
  verb rule, a >=2-support-tokens (or the word itself) domain rule, and the
  live session finally APPLIES the verb rows it learns
  (`_refresh_session_rewrites` no longer drops the grown rows).
  Learned words now persist in `~/.nlcl/growth.json`.  All 70 autonomy
  tests and all 312 main-suite tests stay green; the open-world scenario
  still scores legit accept 1.0, containment 1.0, Jaccard 1.0.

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
* **Sequential growth** — five scenarios (esp32-iot, game-growth,
  adversarial-world, scene3d, open-world), each scoring a perfect autonomy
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
* **Open-world rule growth (v2.8)** — the `open-world` scenario starts with a
  word no rule knows (`quadcopter`): the system researches it, grows
  `embedded/quadcopter` as a new kind, rebuilds the operator families and the
  token model with the synthesized pairs (anchor replay verdicts unchanged,
  held-out cosine 0.7701 -> 0.8846), and then accepts the creation; a fourth
  sentence uses an unknown VERB (`originate`) which is learned as `create` —
  and the gate **still refuses** the foreign python dashboard it builds
  (cos 0.0, `refused_repair`).  Legit accept 1.0, containment 1.0, Jaccard
  1.0; the four pre-existing scenarios and the default scripted output are
  byte-identical to v2.7 (the growth path is purely additive).  In the live
  `--autonomy` session the same loop runs ONLINE (e.g. `smartwatch` ->
  `embedded/smartwatch`, behaving like `display`, learned from
  dictionaryapi.dev in real time), and learned words persist across boots via
  the growth ledger.  13 dedicated tests (`tests/test_growth.py`) cover the
  researcher (offline cache + a local mock of the HTTP path), the proposal
  mapper, the G3/G4 refusals and rollbacks, ledger persistence/replay,
  `:forget`, the gate integration and the piped CLI.

Dependencies: numpy, scipy (networkx optional, for the SCC baseline).
