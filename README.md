# The Homotropic Team
# NLCL — Natural Language Computational Language

**Natural language as the programming language itself.** NLCL turns English
instructions into semantic operations, applies them to a persistent
intermediate representation (IR), and generates code for multiple domains —
under a runtime **invariance gate** that measures, in numbers, what each
change does to the system before it is allowed to land.

> Sentences become semantic tokens → tokens become computational structures →
> structures become a language-independent IR → the IR compiles into
> cooperating modules. Nothing lands in the live state without passing the
> gates.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-432%20passing-brightgreen.svg)](#benchmark-results)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#quick-start)
[![Offline-first](https://img.shields.io/badge/runtime-offline--first-8b5cf6.svg)](#optional-language-model-backends)
[![Architecture](https://img.shields.io/badge/autonomy%20architecture-v4.1-f59e0b.svg)](#the-parallel-tensorbuffer-autonomous-architecture-v40--v41)

*This project is an independent research prototype shared to invite feedback.
It is not affiliated with or endorsed by Anthropic.*

---

## Screenshots

A look at NLCL's interface and workflow:

<table>
  <tr>
    <td align="center"><img src="screenshots/Screenshot%202026-11-26%20024554.png" alt="NLCL screenshot 1" width="100%"></td>
    <td align="center"><img src="screenshots/Screenshot%202026-11-26%20024937.png" alt="NLCL screenshot 2" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><img src="screenshots/Screenshot%202026-11-26%20025356.png" alt="NLCL screenshot 3" width="100%"></td>
    <td align="center"><img src="screenshots/Screenshot%202026-11-26%20025433.png" alt="NLCL screenshot 4" width="100%"></td>
  </tr>
</table>

## What NLCL does

```text
 natural-language instruction
        │
        ▼
 semantic tokens and candidate interpretations
        │        ┌──────────────────────────────────────────────┐
        ▼        │  three-level invariance gate (runtime)        │
 dry-run against a persistent state ──►  L1 gate · L2 discovery │
        │        │  L3 constrained self-modification            │
        ▼        └──────────────────────────────────────────────┘
 universal intermediate representation (IR)
        │
        ▼
 domain-specific code generation  ──►  build · run · simulate
```

The core runs **offline, stdlib + numpy only**. English instructions are
handled by the offline parser; optional language-model backends can help
with non-Latin input, interpretation, and code repair.

## Capability map

| Capability | One-liner | Where |
|---|---|---|
| Invariance gate | Every state-changing op is measured against the discovered invariant subspace before it lands | [Three-level autonomy](#three-level-autonomy-layer-invariance) |
| Autonomous Research Loop | Unknown words are *researched* (L1–L4 web sources, E1–E4 evidence grading) and grown through the same gates | [v3.1](#the-autonomous-research-loop-v31) |
| Parallel tensor thinking | Sentences are a flow of tensor buffers; hypotheses think in parallel branches; new domains are synthesized from researched code | [v4.0](#the-parallel-tensorbuffer-autonomous-architecture-v40--v41) |
| Live thinking | The parallel reasoning is streamed to your terminal *and* your browser in real time | [v4.1](#v41--the-data-pipeline-domain-expansion-live-thinking) |
| Data pipeline | The locked corpus becomes a factory of *measured, quality-screened* synthetic training pairs | [v4.1](#v41--the-data-pipeline-domain-expansion-live-thinking) |
| Hardware self-tuning | The stack detects CPU/RAM/GPU and re-tunes itself — weak laptop or GPU workstation, no config files | [v4.0](#the-parallel-tensorbuffer-autonomous-architecture-v40--v41) |
| Multi-domain codegen | 9 shipped domains + autonomously synthesized new ones | [Domains](#code-generation-domains) |

## Quick start

```bash
python -m nlcl                                   # live session: the full autonomous stack (default)
python -m nlcl examples/game.nl --run            # HTML5 game, headless simulation
python -m nlcl examples/os_backup.nl --run       # one bash/zsh/sh/PowerShell/cmd script from English
python -m nlcl examples/cpp_tank.nl --run        # compiles with g++ and runs the binary
python -m nlcl examples/python_signal.nl --run   # pure-Python system, simulated
python -m nlcl examples/smart_greenhouse.nl --build
python -m unittest discover -s tests             # the full test suite
```

A short interactive example:

```text
> create an object
System: What kind of object would you like to create? (game / python / embedded / ...)
? a game object
  created game object 'object'
System: What properties should object have? (e.g. health, speed, movable, ...)
> give it 100 health, make it movable, and add collision detection
  object: {health: 100}
  object: {movable: True}
  object: {collision: True}
> when health drops below 1, destroy it
> build it
```

The same state in NLCL's IR:

```text
CREATE(domain=GAME, type=object, properties={"health": 100, "movable": true, "collision": true})
BEHAVIOR(target=hero, behavior={"on": "update", "if": "health < 1", "do": [{"op": "destroy"}]})
CONNECT(target=temp, dst=monitor, via=http, properties={"fields": ["temperature"], "interval_ms": 2000})
```

## Command line

Everything is reachable from `python -m nlcl`; the classic
`python -m nlcl.<module>` forms still work and are equivalent.

```bash
python -m nlcl                                   # interactive session (live autonomous stack)
python -m nlcl script.nl [--build|--run]         # run a script of instructions (add --autonomy to gate it)
python -m nlcl -c "create a python dashboard"    # one or more instructions (repeatable)
python -m nlcl --profile low|mid|high|max        # pin a hardware tier instead of auto-detect
python -m nlcl --sandbox                          # research runs, gates tested, commits blocked

python -m nlcl concept "please spin up a game villain called gafolog"   # graph recognizer (offline)
python -m nlcl agent graph|recognize|cycle|selfrepair|rollback|selftest|demo|status
python -m nlcl selftest                          # domain-level self-test (5 pre-registered families)
python -m nlcl auto status|plan|cycle|agent|selfrepair|bench|rollback|diagnose|schedule
python -m nlcl bench [--backend off|auto] [--quick] [--sample N]        # reproducible benchmark
python -m nlcl bench lockbox                     # re-pin the test-split digest
python -m nlcl invariance                        # the full invariance benchmark
```

Inside the interactive session the same tools are available as
`:concept <sentence>`, `:agent <cmd>`, `:selftest`, `:bench [options]`,
`:auto <cmd>`.

## Architecture

NLCL combines three vocabulary mechanisms:

| Mechanism | Description |
|---|---|
| Atomic tokens | Core operations such as `CREATE`, `DELETE`, and `CONNECT` (`nlcl/tokens.py`) |
| Composite tokens | Ordered patterns that combine tokens into higher-level operations |
| Adaptive vocabulary | Teach aliases and define commands; definitions are dry-run against a copy of the state before acceptance |

| Component | Location | Role |
|---|---|---|
| Parser | `nlcl/parser.py` | Offline English rule parser |
| Grammar graph | `nlcl/grammar.py` | Vocabulary + rule-graph fallback for phrasings the frames miss (docs/GRAMMAR.md) |
| Autonomous agent | `nlcl/agent.py` | Word/sentence graphs, APL detection keys, sentence generator, beam search, gated self-repair (docs/AGENT.md) |
| IR and interpreter | `nlcl/ir.py`, `nlcl/interpreter.py` | State, operations, and interpretation |
| Knowledge base | `nlcl/kb/`, `nlcl/knowledge.py` | Ontology, reliability, and learned facts |
| Learning and weighting | `nlcl/learn.py`, `nlcl/weights.py` | Learn rewrite rules and calibrate confidence |
| Modules | `nlcl/modules/` | Domain-specific generators and tools |
| Terminal | `nlcl/shell.py` | Interpret terminal requests and verify command effects in a sandbox |
| Benchmark | `nlcl/bench/` | Reproducible evaluation suites |
| Autonomy layer | `nlcl/autonomy/` | Invariance gate, Schur/Krylov restructuring, constrained self-modification, autonomous research, parallel tensor architecture (docs/INVARIANCE.md) |

The interpreter applies operations to a persistent state and asks for
clarification when it cannot confidently determine the intended domain or
operation. The knowledge base stores ontology, learned reliability, safety
rules, and learned vocabulary. The weighting model uses measurable
interpretation features to estimate confidence; `:why` explains a score.

### Three-level autonomy layer (invariance)

Built into the `nlcl` package itself (`nlcl/autonomy/`) — no separate add-on
to install or invoke. It makes autonomy measurable instead of anecdotal:

* **Level 1 — runtime gate**: rejects operations leaking out of the
  discovered invariant subspace (InvRes 0.0195 → 0.0 at a 3.5% rejection rate);
* **Level 2 — discovery**: invariant-subspace discovery via ordered Schur
  decomposition with a Krylov fallback;
* **Level 3 — constrained self-modification**: projected gradient descent
  under intent-preservation budgets.

The syntactic type system, the invariance transparency matrix and the full
benchmark ship in the same package. `python -m nlcl` boots the live
architecture by default.

```bash
python -m nlcl                # live three-level gate (default interactive session)
python -m nlcl --no-autonomy  # plain session without the gate
python -m nlcl invariance     # full benchmark; 'selftest' for a quick check
```

### The Autonomous Research Loop (v3.1)

The four-ring Autonomous Research Loop (ARL, `nlcl/autonomy/research/`) sits
between the Token Tensor Model and the Level-1 gate, and turns every unknown
word into a governed learning event — a sandboxed preprocessor, not a plugin:

| Ring | Module | What it does |
|---|---|---|
| 1 | `planner.py` | Hypothesis generation (morphology + sentence context + demoted failures), metacognitive source routing, query expansion, API budget |
| 2 | `retriever.py` | The L1–L4 source matrix (dictionaryapi/wiktionary/wordnet → wikipedia/datamuse → stackoverflow/github → open-web deep fetch), autonomous failover, the deep-fetch mandate (a snippet is never evidence) |
| 3 | `distiller.py` | E1–E4 evidence grading, vector conflict resolution against live domain centroids, POS verdict |
| 4 | `reflexive_loop.py` | Failure diagnosis and self-healing: wrong POS → re-plan; aggressive mapping → parse-level downgrade; locked rule → abort; 3 failures → negative sample |

Everything the rings bring home is committed only through the four
invariance gates, tested on a **shadow stack** (a snapshot of the live rule
state — a refused growth never touches the session): G3 locked rules, G4
utility (the grown rules must parse the triggering sentence), G1 anchor
replay + G2 model integrity on the rebuilt stack, then an atomic commit with
full provenance into the growth ledger (`~/.nlcl/growth.json`), the
metacognitive memory (`~/.nlcl/meta_memory.json`) and the audit trail
(`~/.nlcl/research_log.jsonl`).

### The Parallel Tensor-Buffer Autonomous Architecture (v4.0 + v4.1)

v4.0 turns the input into a **flow of tensor states** and makes thinking
**parallel**; v4.1 adds the research layer on top — the data pipeline, the
multi-domain synthesis engine, and live thinking transparency. All of it
lives in `nlcl/autonomy/v4/` and boots inside `python -m nlcl` — no plugins.

| Part | Module | What it does |
|---|---|---|
| TBSM | `tensor_buffer.py` | Sentences as overlapping **Tensor Buffers** (`D_s × D_m × E`: grammar tokens × content words × entity slots); buffer-to-buffer transitions by `einsum` contraction with a fitted operator (kept a contraction); OOV **localized to the exact window**; per-buffer energies; trajectory residual vs the pattern subspace |
| PRO | `parallel_orchestrator.py` | The **Parallel Reasoning Orchestrator**: every POS hypothesis gets its own branch (retrieval + distillation run concurrently); unsupported branches are pruned with the honest reason; the winning branch commits through the same shadow-stack gates — *v4.0 parallelizes the thinking, never the safety* |
| DSE | `domain_synthesizer.py` | The **Domain Synthesis Engine**: researches a domain's code (web, or the baked seed), parses the Python ASTs in a parallel pool, extracts classes/attrs/methods, keeps patterns seen in ≥ 2 files, gates (core replay + own-probe) and **registers a brand-new domain module** — `:synthesize robotics blockchain bioinformatics`, then `create a blockchain block called b with nonce 3` works |
| HW | `hardware.py` | The **hardware profiler**: detects CPU/RAM/GPU of *this* machine, derives the capability tier (`low/mid/high/max`) and self-tunes the whole stack (research workers, deep-fetch pages, token rank, refit epochs, buffer window, data-pipeline budget, network wall budget). A weak machine throttles itself to the sequential v3.1 loop; a strong one thinks in full parallel |

#### v4.1 — the Data Pipeline, Domain Expansion, Live Thinking

* **`:data run`** — the locked corpus becomes a factory of *measured*,
  quality-screened synthetic training pairs: deterministic transforms
  (rename / value / paraphrase / prop / graft), labels dry-run **measured
  through the interpreter** (never invented), four quality gates
  (parse · label · signature dedup · diversity cap), and a K-fold-CV
  recipe/seed selection over the train split only — the test split is
  touched by exactly one final scoring pass. The honest measured result at
  this corpus scale: quality-screened two-step compositions stabilize the
  token model (seed-variance −40%), naive augmentation *hurts*, and the CV
  gate correctly refuses non-validating recipes while still upgrading the
  live model through seed selection alone (0.7701 → 0.8072 held-out
  cosine in the recorded run).
* **`:thinklive <word>`** — the parallel branches spawn, land evidence,
  prune and commit, printed in the terminal **while they happen**.
* **`:thinkweb [port]`** — the same events streamed to any browser on the
  machine: one self-contained HTML page over stdlib Server-Sent Events,
  zero dependencies, fully offline, localhost only (`:thinkweb off` stops
  it). The page shows branch cards, evidence grades and sources,
  strike-through pruning, the selected winner and the gate verdict in
  real time.
* **`:synthesize a b c ...`** — several domains synthesized **concurrently**,
  each through its own full gated ring (offline seed domains: robotics,
  audio, blockchain, bioinformatics; recorded batch: 3/3 registered in
  0.04 s).

```bash
python -m nlcl                          # v4.1 is the live default
python -m nlcl --profile low|mid|high|max
NLCL_PROFILE=low NLCL_WORKERS=2 python -m nlcl      # env overrides
```

Inside the session: `:hw`, `:profile <tier>`, `:buffer <sentence>`,
`:think <word>`, `:thinklive <word>`, `:thinkweb [port]`, `:data run`,
`:synthesize <domain> [...]`.

## Code-generation domains

| Domain | Example output | Free tools and runtimes |
|---|---|---|
| `app` | Tkinter desktop app, packaging scripts, installable PWA | CPython, PyInstaller, browser |
| `python` | Objects, services, hubs, and bridges | CPython |
| `game` | Unity C#, Godot GDScript, HTML5 preview | Unity Personal, Godot, browser |
| `embedded` | Arduino C++, MicroPython, PlatformIO projects | Arduino IDE, PlatformIO, Wokwi |
| `hardware` | Verilog RTL, testbench, synthesis scripts | Icarus Verilog, GTKWave, Yosys |
| `cpp` | C++17 classes, main loop, channels, CMake | g++, Clang, MSVC Build Tools |
| `os` | One script per platform: bash, zsh, POSIX sh, PowerShell, cmd | the shells themselves (`--run` syntax-checks the POSIX ones for free) |
| `3d` | Three.js digital twin and Blender script | Browser, Blender |
| `cad` | OpenSCAD parts and CadQuery models | OpenSCAD, CadQuery, FreeCAD |

Modules are plugins: a module in `nlcl/modules/` that provides a `MODULE` can
add a domain — or the DSE synthesizes one at runtime. Different domain
entities can be connected with channel contracts such as HTTP, MQTT, serial,
SPI, or I²C. A composed system can include `system.json` and a `SYSTEM.md`
guide.

## Example instructions

The offline parser supports common instruction patterns, including:

```text
create 3 enemies with health 30 and color red
create a platform called floor at position 0, 0
create a state machine called door with states closed, open and locked
make wheel a child of robot
hero's speed should be 9
when hero touches gold, increase hero score by 10 and destroy gold
every 3 seconds, if state is red, set state to green
```

It is a rule-based prototype, not a general natural-language understanding
system: it supports common sentence forms rather than all of English.

## Optional language-model backends

Backends are optional. Without a configured backend the offline English
parser still works; a backend can be used for non-Latin input, online
interpretation, and assisted code fixes.

| Backend | Environment variable |
|---|---|
| Ollama | local configuration |
| Groq | `GROQ_API_KEY` |
| Gemini | `GEMINI_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Cerebras | `CEREBRAS_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| Hugging Face | `HF_TOKEN` |
| GitHub Models | `GITHUB_TOKEN` |

The first available backend is selected automatically. Set a model with
`NLCL_<NAME>_MODEL` (for example `NLCL_GROQ_MODEL`) or inspect the
configuration with `:backend status`. Backend availability and free-tier
limits depend on the provider.

## Terminal assistance and safety

NLCL can interpret requests such as listing files, copying or renaming
files, and searching project contents. The terminal suite compares
generated command effects with a reference operation in a sandbox.
File-changing operations are designed to require confirmation and show
proposed changes before they are applied.

Code diagnostics can use installed tools such as Python, Node.js, C/C++
compilers, Icarus Verilog, Verilator, OpenSCAD, and Godot. Online code
repair requires a configured language-model backend; without one, `:check`
can still diagnose issues.

## Benchmark results

Reproducible run of `python -m nlcl.bench` (offline, this code, 2026-12-02;
test split locked, sha256 `a8639957471c`); a result counts as correct when it
produces the same resulting system state as the canonical instruction.

| Metric | Untrained | Trained |
|---|---:|---:|
| Interpretation accuracy | 73.65% | 76.05% |
| Silent error rate | 24.46% | 13.04% |
| Precision when executing | 73.21% | 84.11% |
| Out-of-scope ("nonsense") inputs refused | 1/17 | 13/17 |
| Calibration error (ECE, lower is better) | 0.2089 | 0.0994 |
| AUROC for separating right from wrong | 0.8685 | 0.8651 |
| Median latency per sentence | 0.79 ms | 1.05 ms |
| Terminal: same file-system effect as the meant command | — | 62.16% |
| Terminal: bash + PowerShell verified in a sandbox | — | 21/46 |
| Terminal: unconfirmed destructive file actions | — | 0 |
| Identical interpretation on repeated runs | 184/184 | 184/184 |

### Learning curve

| Training paraphrases per intent (`k`) | Accuracy | Silent errors | Out-of-scope refused | ECE |
|---:|---:|---:|---:|---:|
| 0 | 73.65% | 24.46% | 1/17 | 0.2089 |
| 1 | 73.65% | 16.30% | 12/17 | 0.1435 |
| 2 | 74.25% | 13.59% | 13/17 | 0.1132 |
| 3 | 75.45% | 13.59% | 13/17 | 0.0894 |

### Provenance of these numbers (read this before quoting them)

The lexicon and phrasing rewrites that lifted accuracy from 58.08% (report of
2026-11-23, before the rewrites) to 73.65% were developed while the corpus
test sentences were visible. A per-sentence audit of the change found 30 of
the newly-passing sentences are literal entries of the test split matched by
the new rewrite rules — i.e. **the headline accuracy is corpus coverage after
fitting to the held-out set, not a held-out generalization estimate**. The
pre-rewrite measurement (58.08% / 59.88% on the same 184 sentences) is the
more honest baseline; treat everything between the two as fitting, and
expect real-world paraphrases from other authors to score below it.

To keep this from happening again, the evaluation is now locked:

* `bench/lockbox.txt` pins a sha256 over every held-out sentence;
  `python -m nlcl.bench` verifies it before every run and refuses to report
  on an edited split (re-pin with `python -m nlcl.bench lockbox` only for
  intentional corpus changes, and say so in the report).
* the autopilot (`nlcl/autopilot.py: core_rows`) refuses the test split and
  gates on training paraphrases (development data) only, so it can no longer
  raise the published number without a real improvement.
* `tests/test_regressions.py` runs every file in `examples/` through the
  parser: the flagship game example once shipped with a rewrite that turned
  "when health drops below 1" into a made-up property `health_drop < 1` and
  destroyed the hero at t=0, while the whole test suite stayed green.

These are prototype benchmark results on a small, author-created corpus.
They do not establish broad real-world performance; the comparison a real
product needs (sentences written by people who never saw the parser) has not
been run yet. See the [pre-registered hypotheses](bench/HYPOTHESES.md),
[benchmark report](bench/results/report.md) and
[machine-readable results](bench/results/results.json) for methodology and
full details.

```bash
python -m nlcl.bench --backend off     # offline benchmark
python -m nlcl.bench --backend auto    # language-model comparisons (needs a backend)
```

## The autonomous agent layer

`nlcl/agent.py` (docs/AGENT.md) is the project's autonomous layer. It
replaced the retired torch concept transformer with a **deterministic
word/sentence graph**, and added the capabilities the developer asked for:

* **graphs words and sentences** — a word graph (every known word, its class
  and meaning) and a sentence-transition graph learned from the TRAIN split
  only;
* **generates sentences** — labelled training sentences are *generated* by
  walking the graph (the generator the autopilot trains from), plus SOLVE
  questions from the **APL detection keys** (`nlcl/kb/apl_keys.tsv`:
  sum → `+/v`, average → `(+/v)÷⍴v`, iota → `⍳n`, …), every key dry-run
  validated against the array kernel and refused if it would collide with a
  command word;
* **predicts its own paths and searches** — candidate actions are scored by
  dry-run measurement (the agent *simulates* each path before taking it),
  searched with beam search, and gated exactly like the autopilot;
* **applies the best path to itself** — its rules as before, and its own
  Python code through a test-gated self-repair pipeline (`:auto selfrepair`):
  a patch is applied on a copy first, committed only if the unit suite goes
  green there, atomically, backed up, and rollback-able (`:auto rollback
  code`);
* **safe auto-approve** — `Session(auto_yes=True)` is the default (vocabulary,
  teaches and fixes apply without a confirmation round), while destructive
  file-system intents keep their confirmation gate regardless. `--confirm`
  restores the asking behaviour.

```bash
python -m nlcl agent graph
python -m nlcl concept "please spin up a game villain called gafolog"
python -m nlcl agent selftest
```

## REPL commands

Native session commands include `:help`, `:show`, `:ir`, `:trace on`,
`:build`, `:run`, `:undo`, `:domains`, `:vocab`, `:teach <word> <TOKEN>`,
`:backend status`, and `:quit`. The autonomy layer adds:

| Command | What you see |
|---|---|
| `:pattern` `:metrics` `:history` `:state` | the invariant subset, the counters, the op history, the live world |
| `:growth` `:lookup <word>` `:forget <word>` | words learned from the web — and one researched right now |
| `:audit <word>` `:meta` `:sources` | the full research provenance trail, source reliability, the L1–L4 matrix |
| `:research on\|off` `:sandbox on\|off` | toggle open-world research; block live commits |
| `:hw` `:profile low\|mid\|high\|max` | the detected device, the applied self-tuning, a re-tune |
| `:buffer <sentence>` | the tensor-buffer trajectory: windows, OOV localization, energies |
| `:think <word>` | the parallel branches' full reasoning report |
| `:thinklive <word>` | the same, streamed live into the terminal as it happens |
| `:thinkweb [port]` | the same, streamed live into your browser (offline SSE; `off` stops it) |
| `:data run` | the synthetic data pipeline: compose → measure → screen → CV-select → refit |
| `:synthesize <domain> [...]` | synthesize new domain modules, several at once, in parallel |

## Limitations

- The offline parser covers common English patterns, not unrestricted natural language.
- Persian and other non-Latin input require an online backend.
- Generated code is a starting point, not a verified production product. Toolchains may be needed to build or simulate non-Python targets.
- Online interpretation and code repair depend on the selected model, provider availability, and API limits.
- The benchmark is small and was created by the project author; its results should be treated as preliminary.
- Dedicated hardware for semantic operations is outside the scope of this software prototype.
- The v4.1 data pipeline's measured effect at the current corpus scale is stabilization (variance −40%), not an accuracy jump; the honest numbers are in the report.

## Credits and license

The concept and design goals are by M. M. Shamshiri (2019); see
[PROPOSAL.md](PROPOSAL.md). The prototype was developed with assistance from
Claude through Claude Code. This does not imply endorsement by Anthropic.

Released under the [MIT License](LICENSE).
