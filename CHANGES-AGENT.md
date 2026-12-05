# The autonomous agent delivery — what changed and why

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

Full design document: `docs/AGENT.md`.  Tests: `tests/test_agent.py` (21 new
tests; the whole suite is **295 tests, all passing**, stdlib only, no torch).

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
    python -m unittest discover -s tests         # 295 tests, all green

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
