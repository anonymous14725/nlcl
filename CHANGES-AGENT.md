# The autonomous agent delivery — what changed and why

## v4.1 — the Data Pipeline, parallel domain synthesis, live thinking

Three research layers on top of v4.0, all inside the same gates:

1. **The Data Pipeline (Ring R-D, `v4/data_pipeline.py`)**: the locked
   corpus becomes a synthetic-data factory. Deterministic transforms
   (rename / value / paraphrase / prop / graft, single- and two-step)
   compose candidates from the TRAIN split only; every candidate is
   dry-run through the interpreter so its target is MEASURED, never
   invented; four quality gates screen the set (parse, label, signature
   dedup, diversity cap); a K-fold-CV over the train split selects the
   recipe and the SGD seed, and the control baseline pays the identical
   protocol — the test split only ever scores.  Live: `:data run`.
   The honest measured result: quality-screened two-step compositions
   stabilize the token model (seed-variance −40%), naive augmentation
   hurts, and the CV gate correctly refuses non-validating recipes.
2. **Parallel domain synthesis (`v4/domain_synthesizer.py`)**: several
   domains synthesize CONCURRENTLY, each through its own full gated ring;
   two new offline seed domains (blockchain, bioinformatics) join
   robotics and audio.  Live: `:synthesize robotics blockchain
   bioinformatics` → 3/3 registered in 0.04s.
3. **Live thinking transparency (`v4/live_think.py`)**: a thread-safe
   ThinkEventBus publishes every parallel step (spawn → evidence → prune →
   select → gate → done); `:thinklive <word>` streams it into the terminal
   and `:thinkweb [port]` serves it to any browser on the machine through
   a dependency-free stdlib SSE page (fully offline, localhost only).

Hardware-adaptive: the pipeline budget (60/160/320/480 candidates), CV
folds and seeds scale with the detected tier.  Tests: `test_v41.py`
(17 tests) — 121 autonomy tests total, all green.

## v4.0 — the Parallel Tensor-Buffer Autonomous Architecture

The paradigm shift: sentences are a flow of tensor states (TBSM buffer
windows with a learned contraction transition operator), thinking is
parallel (the PRO branches on every POS hypothesis at once), new domains
are synthesized from researched code (DSE, AST-extracted blueprints gated
by a core replay), and the stack self-tunes to the detected hardware
(CPU/RAM/GPU → tier → tuning).  Live commands `:hw :profile :buffer
:think :synthesize`, the `--profile` flag, `NLCL_PROFILE`/`NLCL_WORKERS`.
Full blueprint: `docs/NLCL_Parallel_Tensor_Buffer_Architecture_v4.0.md`.

## v3.1 — the Fully Autonomous Research Loop (4-ring ARL)

The open-world growth of v2.8 asked one question the loop itself could not
answer: **who decides what a word means before it is allowed into the
rules?**  v3.1 gives the decision to a four-ring research loop
(`nlcl/autonomy/research/`) that sits between the Token Tensor Model and the
Level-1 gate — a sandboxed preprocessor, not a plugin:

1. **Ring 1 — planning & metacognition** (`planner.py`): POS hypotheses from
   morphology priors and the position of the word in the user's sentence,
   with every hypothesis that already died on a gate DEMOTED in
   `meta_memory.json`; metacognitive routing orders the L1-L4 source matrix
   by learned per-bucket reliability; queries expand dynamically
   (`define X`, `X <domain> definition`, compound windows); confident
   hypotheses spend fewer API calls, retries may spend more.
2. **Ring 2 — adaptive multi-source retrieval** (`retriever.py`): the tier
   matrix — L1 authoritative lexicons (dictionaryapi, wiktionary, wordnet),
   L2 technical/encyclopedic (wikipedia, datamuse, searches), L3 engineering
   (stackoverflow, github), L4 the open web — queried concurrently with a
   bounded pool, with autonomous failover when a tier stays silent and the
   **deep-fetch mandate** (a search snippet is NEVER evidence: the result
   page is fetched and its definition sentences extracted).
3. **Ring 3 — evidence distillation** (`distiller.py`): E1 (authoritative
   direct) to E4 (unresolved) grading; **vector conflict resolution** —
   when sources disagree on the POS, each candidate definition is projected
   onto the live module vocabulary and the highest-cosine definition wins
   (domain projection by semantic similarity, not keyword matching); the
   demoted hypotheses contribute negative priors so evidence alone cannot
   revive a POS that already failed a gate.
4. **Ring 4 — the reflexive feedback loop** (`reflexive_loop.py`): G4 failed
   -> the POS hypothesis was wrong, Ring 1 re-plans and retries; G1/G2
   failed -> the mapping was too aggressive, downgrade to parse-level
   growth; G3 -> abort, a locked rule is sacred; after 3 failed attempts
   the word is a **negative sample** and future encounters skip research
   entirely (the system knows what it cannot learn).

The commit path is the v2.9 contract made atomic: `orchestrator.py` tests
every proposal on a **ShadowStack** (a snapshot of the grown rows, the
module kinds, the session rewrites, the operator/token models — a refused
growth never touches the live session), runs G3 (locked rules) -> G4
(utility: the grown rules must parse the triggering sentence) -> G1 anchor
replay + G2 model integrity on the rebuilt stack, and commits with full
provenance (grade, extracted definition, corroboration count, source URLs,
gate results) into the growth ledger, the metacognitive memory and the audit
trail `~/.nlcl/research_log.jsonl` (`:audit <word>` replays it).

Two coherence rules came out of the first live runs: a verb proposal now
carries the verb sense's own gloss (not the noun's), and a word in noun
position (right after a determiner) is never rewritten by a learned verb row
(`RewriteTable` guards the determiner position, so 'create a klaxon' no
longer becomes 'create a create').  `python -m nlcl` boots the whole loop by
default; `--sandbox` runs research and gates but blocks the commits.

## v2.0 — the agent learns from the developer and audits itself

The first field run of v1.1 closed green but left three observations the
developer refused to leave as "follow-ups for a human": **the agent itself
must learn what the developer says, understand it correctly, and write the
code into its own domain.** v2.0 makes those three points the agent's own
job:

1. **`edges: 0` in the word graph** — `SentenceGraph.build()` never passed
   the corpus to `WordGraph.build()`, so the co-occurrence edges (the
   "graph the words" half of the world model) were never counted.  The
   train pairs (surface **and** canonical sides) now feed the word graph:
   **239 corpus edges**, `neighbours(word)` reads them back.  The audit
   checks the number and says so when a graph degenerates into a bag of
   words.
2. **the 6 self-breaking generated sentences** — root cause found and fixed:
   the agent's own generator emitted random entity names that collide with
   words it knows (`five`, `nine`, `made`, `menu`, `mega` — number words,
   command words, kinds): the sentence then breaks its own parse.  The
   generator now has a **runtime-derived name taboo** (`_fresh_name` /
   `_name_taboo`: number words, function words, the surface map, command
   words and the whole live word graph — it grows with everything the agent
   later learns).  And the **reflective audit** (`audit()`, ridden by every
   cycle) re-derives exactly this diagnosis from measurement: it sweeps
   the tree's own generator (in a subprocess, self-contained so it also
   runs on older trees), and when it finds collisions it **writes the
   name-taboo cure into its own Python source through the test gate**
   (`apply_own_patch`: the patch lives on a copy of the tree until the unit
   suite is green there; then commits atomically, with backup, journal and
   `rollback code` undo — the replacement source taken from the live
   methods, so the cure never drifts from the code the agent runs).  This
   is the "apply the best solution to itself, including its own code" loop,
   demonstrated by a test that plants the old defective generator and
   watches the agent cure it.
3. **`11/12` APL keys** — the v1.1 fix (substitute **both** `v` and `n`
   placeholders on the verification path) is retained, and
   `verify_solve_detailed()` now reports **full forensics** for every
   failing or skipped SOLVE question (word, notation, reason, expected,
   got) instead of silently under-counting.  The audit keeps watch for the
   whole class.

**The developer dialog** (`hear()`, `python -m nlcl agent hear '...'` /
`:auto learn '...'`): the agent listens to a statement, understands it,
and **writes the learning into the domain itself** —
`learn word "zap" means delete` (class inferred from the target when
unsaid), `learn word critter is a kind meaning enemy`, `learn apl key
"sigma" is +/v`.  Discipline: deterministic parse → validate-before-accept
(new word, no command word, real member of the class, probe sentences the
agent itself generates must come out right) → the **test gate** (unit suite
green with the fact on disk, else atomic rollback) → commit with kb backup,
journal (`nlcl_auto/kb_patches.jsonl`) and `rollback kb` undo.  Refusals
always carry a reason; a sentence it already understands comes back as
`understood`, never rewritten.

Also fixed in passing: `_commit_applied` (the shared commit machinery) now
takes **all** backups before touching any live file, so a patch group with
several patches to one file restores the true pre-patch content (the
`sha_before` was recorded after the file had already been patched).

New tests: `DeveloperDialog` (7) and `ReflectiveAudit` (5) — including the
end-to-end proof that the agent detects a planted generator defect and
cures its own code through the gate, with rollback afterwards.  The suite
is now **310 tests, all green**, stdlib only, offline, no torch.

---

## v1.1 — cycle diagnostics (answers a real first run)

A first `agent cycle` on a fresh unzip surfaced three defects in v1.0, all
fixed here:

1. **`self-repair: 0 failing test(s)` while the suite was actually green.**
   `run_tests()` always invoked `unittest discover -s tests -t .`, which
   needs `tests/__init__.py` — the tree had none, so discovery raised
   `ImportError: Start directory is not importable` and exited rc=1
   *without printing any FAIL/ERROR line*: the parser saw "0 fails" and
   reported a confusing zero.  Fixed both ways: the command now adapts to
   the tree (`-t .` with `tests/__init__.py`, plain discovery without),
   **and** `tests/__init__.py` is shipped.  A run that exits non-zero with
   no printed failures is now reported as a *broken runner* with its stderr
   tail, never as "0 failing test(s)".
2. **`apl keys: 11/12`.**  The cycle's own verification snippet substituted
   only the `v` placeholder; `iota`'s notation `⍳n` also uses `n` (the count
   of indices).  The verification (extracted to `verify_solve()`) now
   substitutes both, as the generator always did: **12/12**.
3. **`beam search: 0 path(s) explored` on an 8-core, 8-minute budget.**  The
   search's deadline was `t0 + 70%·budget`; when the measurement passes
   (scoring 49k sentences + the gate numbers) consumed the budget first, the
   search was starved to zero.  The search now always keeps a one-minute
   slice of the budget for itself, and a zero in the log always carries its
   reason (`no candidate actions were built...` / `the measurement passes
   consumed the time budget...`).  Also removed a dead `passes([])` call
   that burned one full gate pass per cycle for nothing.

New tests: `CycleDiagnostics` (solve verification 12/12 incl. iota, beam
zero-reasons, discovery with/without `tests/__init__.py`, broken-runner
report) — the suite is now **299 tests**.

---

The request this delivery answers: make NLCL a **self-centred, autonomous
agent** — one that *graphs words and sentences*, *generates its own training
sentences*, *predicts its own paths*, *searches* them, and *applies the best
one to itself* (its rules and, gated, its own Python code); **remove the
"next concept modeling" technology** (the torch transformer whose benchmark
section was `next_concept_graph`) and put **APL words to work as the
detection key set**; and **approve what the developer asks for** (safely).

The line in the old diagnosis report — *"Code is never changed
automatically. Use `:fix <file>: <what is wrong>` (asks before writing) for a
code defect."* — is now: **code IS changed by the agent, but only through a
test-gated, backed-up, rollback-able pipeline.**

Full design document: `docs/AGENT.md`.  Tests: `tests/test_agent.py` (25 new
tests; the whole suite is **299 tests, all passing**, stdlib only, no torch).

## New files

| File | What it is |
|---|---|
| `nlcl/agent.py` | The autonomous agent layer (~1,150 lines, stdlib only): `WordGraph`, `SentenceGraph` (recognizer + generator + deterministic next-concept stats), `load_apl_keys()` (validated APL detection keys), `beam_search()` (predicted paths), `cycle()` (the agent loop), `self_repair()` / `rollback_code()` (the gated code plane), and the CLI (`python -m nlcl agent ...`). |
| `nlcl/kb/apl_keys.tsv` | 21 APL detection keys (`sum → +/v`, `average → (+ /v)÷⍴v`, `maximum → ⌈/v`, `iota → ⍳n`, `double → 2×v`, …), every row dry-run validated against the array kernel `nlcl/minipl.py` at load; a key that would collide with a command word is refused (`mean` is a DEFINE grammar word and is skipped). 20 keys load; the keys also become the solver's persistent taught vocabulary. |
| `tests/test_agent.py` | 21 tests: APL keys (validation, non-collision, solver integration, end-to-end answers), recognizer (the 5 pinned cases the retired concept layer shipped, out-of-domain refusal, unseen-name copy pointers, variant-noise filter, session fallback), generator (labels, determinism, solve rows, graph stats), beam search, the agent cycle (commits gated rules), and self-repair in an isolated sandbox (repair-through-the-gate, rollback, patch rejection, green-tests no-op). |
| `docs/AGENT.md` | The architecture document for all of the above. |

## Removed

| File | Why |
|---|---|
| `nlcl/concept.py` | The torch "next concept" transformer — the `next_concept_graph` technology.  Its role (paraphrase → canonical NLCL, propose-never-execute, ask-below-threshold, copy-pointer names) is now carried by the deterministic graph recognizer. |
| `nlcl/concept_model.pt`, `nlcl/concept_bench.pt` | Its weights (4.8 MB of binaries gone; the project is torch-free again). |
| `tests/test_concept.py` | Replaced by `tests/test_agent.py`. |

The `concept` CLI subcommand, `python -m nlcl concept ...` and the `:concept`
REPL command **still work** — they now run the graph recognizer (`--demo`,
`--selftest`, `--json`, `--context` all preserved).

## Changed

| File | Change |
|---|---|
| `nlcl/__main__.py` | `concept` routes to the graph recognizer; new `agent` subcommand + `:agent` REPL command; `--confirm` flag restores the asking behaviour (auto-approve is the new default). |
| `nlcl/solver.py` | `TAUGHT` starts from the validated APL detection keys (persistent baseline, loaded at import) — the "taught math words are session state only" limitation is closed for the baseline. |
| `nlcl/runtime.py` | (1) `Session(auto_yes=True)` by default — the developer's safe auto-approve: vocabulary proposals, teaches and `:fix` apply without a confirmation round, each with its backup; a below-threshold reading is executed **with a note** (`auto-approved below-threshold reading ...`).  (2) Destructive file-system intents keep their confirmation gate **regardless of auto_yes** — that is what makes the auto-approve safe.  (3) When the rules parser finds nothing, the session falls back to the graph recognizer (proposes, never executes; below threshold it still asks).  (4) `:auto` grew `agent`, `selfrepair`, `rollback [code]`. |
| `nlcl/autopilot.py` | `diagnose()` now states the new code contract (gated self-repair + rollback) instead of "code is never changed automatically"; `python -m nlcl auto agent|selfrepair` entry points; the module docstring reflects that the code plane belongs to the agent layer. |
| `tests/test_autopilot.py`, `tests/test_v2.py`, `tests/test_online.py` | Contract tests updated for the new defaults (auto-approve notes, still-asking variants kept, direct-applied fixes with backups).  The invariant "a plain data-plane cycle never edits Python source" is still asserted and still true. |
| `README.md`, `README-SOLVE.md`, `docs/AUTOPILOT.md`, `bench/CONCEPT_LAYER.md` | Documented the agent layer, the APL keys, the two planes (data/code), and marked the concept layer RETIRED (historical report kept). |

## The architecture in one paragraph

The agent **graphs** the vocabulary (`WordGraph`: 896 words with class and
meaning, APL keys included) and the sentence transitions
(`SentenceGraph`: 6,727 train pairs → 6,891 transition edges learned from the
**train split only**; the locked test split stays untouched).  It
**generates** its own labelled training sentences by walking the graph
(surface variants learned by aligning train paraphrases with their canonical
gold — `named→called`, `having→with`, `monsters→enemies` — with positional
noise filtered out), plus SOLVE questions generated from the APL keys with
their closed-form answers, which the cycle verifies end-to-end.  It
**predicts** candidate paths by dry-run measurement on probe sentences
(simulating its own future), **searches** them with beam search, and **applies**
only the path that passes the gates (core accuracy may not drop, silent
errors may not rise, the word set must improve, every enabled user module
must still pass) — committing through the same atomic rules.tsv /
quarantine.tsv / params.json machinery the autopilot uses, and repairing its
own Python code through a pipeline that applies patches on a **copy** first
and commits only what makes the whole unit suite green there.

## Try it

    python -m nlcl agent graph                  # the graphs + deterministic next-concept stats
    python -m nlcl agent recognize "please deploy a game coin named zuva"
    python -m nlcl concept --demo               # graph -> rules -> executed state
    python -m nlcl agent cycle --minutes 8      # one autonomous cycle
    python -m nlcl auto selfrepair              # gated code self-repair
    python -m nlcl auto rollback code           # undo the last committed code patch
    python -m unittest discover -s tests         # 299 tests, all green

## Deliberate limits (stated plainly)

* The recognizer covers the frame families above, not unrestricted English —
  same scope discipline as the retired concept layer and the offline parser.
* Offline (no LLM backend) the self-repair code plane only takes verifiable
  mechanical patches (the restore family, or patches the developer supplies);
  with a backend the fixer proposes search/replace patches — every candidate
  still must pass the test gate.  Nothing is ever invented offline.
* `Session(auto_yes=True)` executes below-threshold readings with a note —
  opt out with `--confirm` (CLI) or `auto_yes=False`.
* A plain autopilot/agent data cycle still never touches Python source (that
  invariant is still tested); code changes happen only through the gated
  self-repair pipeline.
