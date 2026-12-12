# SOLVE — a math & logic layer for NLCL (architectural diff)

**Natural-language *questions* join the language.** This tree is the upstream
NLCL prototype with one new capability: the **SOLVE action**. Questions (not
commands) are answered by two deterministic engines that were already in the
project or sit beside it — no new dependencies, no neural network, same MIT
licence.

```text
? what is the sum of the first 10 squares
  -> +/(⍳10)*2      -> 385

? if x plus 3 equals 10, what is x
  -> X = 7            (embedded Prolog: unification + backtracking)

? the average age of ali sara and nima
  -> Prolog retrieves the facts, APL computes   -> 41.3333
```

| Route | Engine | Example |
|---|---|---|
| array | `nlcl/minipl.py` — APL subset kernel (new, ~250 lines, stdlib only) | `what is the sum of the first 10 squares` → `+/(⍳10)*2` → `385` |
| logic | `nlcl/prolog.py` — **the project's own embedded Prolog engine** (reused, unchanged) | `if x plus 3 equals 10, what is x` → `X = 7` |
| mixed | Prolog retrieves facts, APL computes | `the average age of ali sara and nima` → `41.3333` |

Since the agent layer, the array route also speaks through the **APL detection
keys** (`nlcl/kb/apl_keys.tsv`): `what is the maximum of 3 7 2` → `⌈/3 7 2` → `7`,
with every key dry-run validated against the kernel.  See `docs/AGENT.md`.

Division of labour: **unknowns / relations / search → Prolog** (unification,
backtracking); **structure / bulk arithmetic → APL** (rank polymorphism,
reductions). The pipeline stays the same one NLCL already had:
`sentence → SOLVE op in the IR → runtime → engine → answer`.

## The diff, file by file (upstream → this tree)

| File | Change |
|---|---|
| `nlcl/minipl.py` | **new** — the APL-subset array kernel (values, scalar extension, monadic/dyadic verbs, reductions, reshape; right-to-left, no precedence) |
| `nlcl/solver.py` | **new** — question frames (`question_op`), the `Solver` class (Prolog facts + execution), adaptive vocabulary with dry-run validation |
| `nlcl/ir.py` | `"SOLVE"` added to `META_ACTIONS` (next to `SHOW`, `RUN`, `FIX`) |
| `nlcl/interpreter.py` | `SOLVE` routed to meta ops (like `FIX`: no state mutation, the runtime handles it) |
| `nlcl/parser.py` | one whole-sentence branch in `parse()`, placed **before** the behaviour branch (`if x plus 3 equals 10, what is x` would otherwise be eaten as a behaviour rule) |
| `nlcl/weights.py` | `SOLVE` frame joins the verbless-penalty exception list (like `FIX`/`DEFINE_WORD`) |
| `nlcl/runtime.py` | `Session.solver`, `_meta` executes SOLVE ops, `:teach <word> means <notation>` (dry-run validated), `:solve [facts|taught]` status, HELP lines |
| `tests/test_solve.py` | **new** — 12 tests (kernel, frames, end-to-end, teach, non-hijack) |
| `examples/solve_demo.nl` | **new** — runs through the parser regression gate like every other example |

Run it:

    python -m nlcl examples/solve_demo.nl
    python -m nlcl -c "what is the sum of the first 10 squares"
    python -m unittest tests.test_solve

## Design decisions worth knowing

1. **English order vs APL order.** APL evaluates right-to-left with no
   precedence; English arithmetic is left-to-right. When the solver compiles
   plain arithmetic it inserts parentheses so English meaning survives:
   `what is 12 times 8 plus 4` → `((12×8)+4)` → `100` (not `12×(8+4)`).
2. **Frames only fire on question shapes.** A non-anchored frame (e.g.
   `the sum of <numbers>`) fires only when the sentence is a wh-question or
   the frame covers most of it — `create an object with the sum of 3 4 5`
   still parses as a creation. This is regression-tested.
3. **Facts persist in a Prolog database** for the session (the persistent-state
   idea, applied to logic); `age/2` and `older/2` are asserted from English,
   transitivity and "oldest" are derived by rules.
4. **Teaching is dry-run validated.** `:teach total means +/v` is probed on
   `⍳5` *before* acceptance; a notation that does not evaluate
   (`:teach broken means (+/v)÷0`) is rejected and nothing is learned — the
   same validate-before-accept rule as the rest of NLCL's adaptive vocabulary.
5. **No new dependencies.** Both engines are stdlib-only, like the core.
   The Prolog engine is upstream NLCL's own (`nlcl/prolog.py`), used today
   for its knowledge base; SOLVE is its second job.

## Known scope of this prototype (stated plainly)

- The frame set is deliberately narrow (rule-frame prototype, exactly like
  upstream NLCL's offline parser); free paraphrases are not covered.
- One vector parameter (`v`) for taught words; no multi-parameter macros.
- Equations use generate-and-test over `-100..100`, not CLP(FD); no symbolic
  algebra (that still needs CLP or SymPy — unchanged from the discussion).
- `TAUGHT` words now have a **persistent baseline** (the APL detection keys load at import); words taught at runtime with `:teach` are still session state.
- The logic fact base is per-session; no `:kb` integration yet.

## The agent layer added on top of SOLVE (this delivery)

| File | Change |
|---|---|
| `nlcl/kb/apl_keys.tsv` | **new** — the APL detection keys (sum → `+/v`, average → `(+ /v)÷⍴v`, iota → `⍳n`, …), dry-run validated against `nlcl/minipl.py` at load and refused when they would collide with a command word |
| `nlcl/agent.py` | **new** — the autonomous agent: word/sentence graphs, the graph recognizer that replaced the torch concept layer, the sentence generator, beam search over predicted paths, the agent cycle, and the test-gated self-repair pipeline for its own code (docs/AGENT.md) |
| `nlcl/solver.py` | loads the APL keys into `TAUGHT` at import — the taught math words are now a persistent baseline, not session-only state |
| `tests/test_agent.py` | **new** — 21 tests: keys, recognizer, generator, beam search, cycle, sandboxed self-repair |

## Provenance

Upstream: NLCL by M. M. Shamshiri (MIT licence, see README/LICENSE), prototype
built with Claude Code. This SOLVE layer was added as an architectural
experiment (APL array layer + reuse of the embedded Prolog engine) and is
offered under the same MIT licence.
