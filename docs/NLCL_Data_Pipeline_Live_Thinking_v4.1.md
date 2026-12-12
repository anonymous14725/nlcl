# NLCL v4.1 — the Data Pipeline, Domain Expansion and Live Thinking

> **Implementation status**: this architecture is implemented and live inside
> `python -m nlcl` — `nlcl/autonomy/v4/` (`data_pipeline.py`, `live_think.py`,
> plus the DSE batch mode), wired through `nlcl/autonomy/integration.py`
> (AutonomyGate).  Live commands: `:data run`, `:thinklive <word>`,
> `:thinkweb [port]`, and `:synthesize <d1> <d2> ...` (multi-domain, parallel).

## 1. Executive summary

v4.0 made language a flow of tensor states and made thinking parallel.
v4.1 answers the three research questions that follow from it:

1. **The data bottleneck.** The deep models (the token tensor model in
   particular) are trained on a LOCKED corpus of ~100 train pairs — the
   single biggest accuracy ceiling. v4.1 adds a **Data Pipeline** that turns
   the locked corpus into a factory of *measured, quality-screened* synthetic
   pairs, and — importantly — reports the honest, variance-aware result:
   synthetic data is a **stabilizer** at this corpus scale, not a miracle.
2. **The domain frontier.** The DSE could build one domain at a time; v4.1
   makes it a **parallel batch engine** (`:synthesize robotics blockchain
   bioinformatics` synthesizes all three domains concurrently, each through
   its own gated ring).
3. **The black box.** Parallel thinking was invisible while it happened;
   v4.1 publishes every step of it on a **ThinkEventBus** — streamed into
   the terminal (`:thinklive`) and into any browser on the machine
   (`:thinkweb`, stdlib Server-Sent Events, fully offline).

All of it runs through the SAME invariance gates (G1–G4) as before:
v4.1 parallelizes and instruments the thinking — never the safety.

## 2. The Data Pipeline (Ring R-D)

### 2.1 Compose → measure → screen

```
 locked corpus (TRAIN split only)
        │  deterministic, seeded transforms
        ▼
 candidate sentences ──►  dry-run through the interpreter on the
        │                ORIGIN context state  ──►  MEASURED target vector
        ▼                    (the label is never invented)
 quality gates:
   Q1 parse   the candidate must produce state-changing ops
   Q2 label   the measured target must be non-zero
   Q3 dedup   the (syntactic, semantic) token signature must be new
              — against the train set AND within the synthetic set
   Q4 cap     a per-origin diversity cap (no template flooding)
        ▼
 screened synthetic pairs ──►  K-fold CV over the TRAIN split selects the
                               RECIPE and the SGD SEED  ──►  final refit
                               ──►  ONE scoring pass on the TEST split
```

Five transforms compose the candidates (single-step and two-step
compositions):

| transform | example |
|---|---|
| rename | `create a game player called hero` → `… called cobalt` |
| value | `with health 100` → `with health 120` (label moves too) |
| paraphrase | ATOMIC synonyms: `create` ↔ `build`/`make`, `called` ↔ `named` |
| prop | `with health 100` → `with speed 20` |
| graft | `make hero movable` → `make hero movable with wall 47` |

Two properties fall out of the design and are worth stating:

* **Paraphrases dedup themselves.** NLCL's grammar tokenization maps
  synonyms to the same ATOMIC token (`create/build/make` → `CREATE`), so a
  pure paraphrase has the SAME token signature as its origin — gate Q3 drops
  it. This is correct behavior for the token model: a paraphrase adds no
  new input information. (It would matter for a future character-level
  model, which is why the transform still exists in the pool.)
* **Value jitters also dedup.** Numbers collapse to `#num` in the semantic
  channel — a jittered value changes the measured LABEL but not the model
  input, so Q3 correctly refuses to ship it as "new data" (it would inject
  label noise at the same input point). Value only earns its place inside
  two-step compositions.

### 2.2 The fairness protocol

Every choice is made without touching the test split:

* a deterministic K-fold split of TRAIN is the only validation surface;
* the recipe (all screened / single-step only / two-step compositions) is
  selected by mean fold cosine;
* the SGD seed is selected on the same folds (CP-factor SGD has genuinely
  bad seeds — on a 94-pair corpus, held-out cosine swings ±0.05 between
  seeds);
* the CONTROL baseline pays the identical protocol with zero synthetic
  pairs, so the ONLY difference between control and augmented is the
  synthetic data;
* a recipe is used at all only if its CV beats the control's CV.

### 2.3 The honest result (2026-12-12, locked corpus, 5 seeds)

| training set | n | held-out cosine (mean ± sd) | MSE |
|---|---|---|---|
| control (train only) | 94 | **0.829 ± 0.033** | 0.0285 |
| single-step synth | 94+28 | 0.789 ± 0.058 | 0.0416 |
| two-step compositions | 94+20 | **0.832 ± 0.022** | 0.0313 |
| all screened | 94+48 | 0.802 ± 0.034 | 0.0422 |

Read carefully — this is the point of doing the research:

1. **Naive synthetic data HURTS** (single-step −0.04, all-mix −0.03): cheap
   augmentation floods the training set with near-copies and
   out-of-distribution grafts.
2. **Quality-screened two-step compositions stabilize training**: the mean
   matches control (+0.003) while the seed variance drops ~40%
   (0.033 → 0.022). At this corpus scale the effect is a reliability gain,
   not an accuracy jump.
3. **The CV gate works**: in the live session the pipeline correctly
   refuses to ship a synthetic recipe that does not validate
   (`selected recipe: none — the synthetic set was NOT used`), and still
   upgrades the live model through seed selection alone
   (boot 0.7701 → CV-selected control 0.8072 held-out cosine).
4. The honest conclusion for the roadmap: at ~100 pairs, the token model is
   data-quality saturated; the next real accuracy jump needs a bigger raw
   corpus or a deeper architecture, not more augmentation of this one.

### 2.4 Live command

```
:data run
   [data] candidates 160 -> kept 48 (invalid 2, duplicate 96, over-cap 14)
   [data] recipe selection — K-fold CV over the TRAIN split:
     control (no synth)      n=0   cv cosine=+0.8489
     all screened            n=48  cv cosine=+0.8262
     single-step only        n=28  cv cosine=+0.8420
     two-step compositions   n=20  cv cosine=+0.8465
   [data] selected recipe: none — the synthetic set was NOT used
   [data] held-out cosine — boot 0.7701 | control 0.8072 | +synthetic 0.8072
```

The hardware profile scales the pipeline (candidate budget 60 / 160 / 320 /
480 for low / mid / high / max tiers), so the same command is cheap on a
weak laptop and thorough on a workstation.

## 3. Domain expansion (DSE batch mode)

`:synthesize` now takes SEVERAL domains and runs them concurrently — each
through its own full ring (gather → parallel AST → blueprint → per-domain
gates → register), exactly as the single-domain path does:

```
:synthesize robotics blockchain bioinformatics
   [synth] parallel batch: robotics, blockchain, bioinformatics
   robotics:        3 files -> kinds mobilerobot/robot/robotarm,
                    props position/speed/payload/battery, verbs move
   blockchain:      3 files -> kinds block/blockheader/transaction,
                    props timestamp/previous_hash/nonce/signature,
                    verbs compute_hash/mine
   bioinformatics:  3 files -> kinds alignment/gene/sequence,
                    props score/length/sequence/position/identity,
                    verbs gc_content
   [synth] batch: 3/3 domain(s) registered in 0.04s (parallel workers=3)
```

Two new offline seed domains join `robotics` and `audio`: `blockchain`
(Block/BlockHeader/Transaction structure) and `bioinformatics`
(Sequence/Gene/Alignment structure). Online, the L4 open-web path gathers
the same shapes from live GitHub/docs; the seed is the deterministic,
sandboxed fallback of the same pipeline.

## 4. Live thinking (the ThinkEventBus)

The PRO now publishes every observable step of a parallel thinking pass:

```
think_start → spawn (per branch) → evidence (per branch) →
prune (losers) → select (winner) → gate (verdict) → done
```

Two viewers subscribe to the bus:

* `:thinklive <word>` — the terminal: the branches fire, land evidence,
  prune and commit, printed WHILE they happen;
* `:thinkweb [port]` — a browser page (single self-contained HTML + SSE,
  stdlib `http.server`, zero dependencies, fully offline). The page shows
  branch cards per hypothesis, evidence grades and sources, strike-through
  on pruning, the selected winner and the gate verdict, in real time.
  `:thinkweb off` stops the server.

```
:thinkweb 8765
  [thinkweb] LIVE at http://127.0.0.1:8765/ — open it in a browser…
GET /            -> 200, page contains "Live Parallel Thinking"
GET /api/events.json -> 12 events:
   [think_start, spawn×3, evidence×3, prune×2, select, gate, done]
```

The viewer never starts unless asked, is served on localhost only, and a
viewer failure can never break thinking (every emit is try/except-guarded).

## 5. File map

```
nlcl/autonomy/v4/
├── data_pipeline.py        # R-D: compose -> measure -> screen -> CV -> refit
├── live_think.py           # ThinkEventBus + terminal printer + SSE viewer
├── domain_synthesizer.py   # + synthesize_many(), blockchain/bioinfo seeds
├── parallel_orchestrator.py# + bus hooks (spawn/evidence/prune/select/gate)
├── hardware.py            # + datapipe_candidates / cv_folds / cv_seeds
└── models.py               # + SyntheticPair, PipelineReport
nlcl/autonomy/integration.py  # + :data / :thinklive / :thinkweb wiring
nlcl/__main__.py              # + the v4.1 banner lines
nlcl/autonomy/tests/test_v41.py
```

## 6. Test coverage

`test_v41.py` (17 tests, all green alongside the 17 v4.0 tests and the
104 v3.x tests — 121 autonomy tests total):

* bus: subscribe/unsubscribe, error isolation, 40-thread concurrency;
* live: the full ordered event trace for a real `:think` pass, terminal
  rendering, the honest refusal trace for an unanswerable word;
* web: page served, JSON API replay, SSE stream, ephemeral-port bind, stop;
* pipeline: quality gates (kept > 0, measured targets, signature dedup,
  accounting), external re-parse of kept sentences, CV report shape,
  hardware budget scaling;
* DSE batch: 3/3 registration, per-domain structure, invalid names refused.
