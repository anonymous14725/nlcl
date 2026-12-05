# The agent layer (nlcl/agent.py)

NLCL's autonomous layer. It replaced the retired torch "concept layer"
(a next-token transformer whose benchmark section was literally called
`next_concept_graph`) with a **deterministic graph**, and upgraded the
autopilot from *"improves its own rules"* to a self-centred agent that
**graphs words and sentences, generates its own training data, predicts its
own paths, searches them, and applies the best one to itself**.

    python -m nlcl agent graph|recognize|cycle|hear|audit|selfrepair|rollback|selftest|demo|status
    python -m nlcl concept "please spin up a game villain called gafolog"   # same CLI, graph recognizer

## The pieces

### 1. Graphs (the world model)

* **Word graph** (`WordGraph`) — every word NLCL knows: the lexicon TSVs, the
  module kinds/keywords and the **APL detection keys**, each node with its
  class (`verb|kind|prop|adj|apl|function`) and its canonical meaning.
  This is the "graph the words" half.
* **Sentence graph** (`SentenceGraph`) — word-transition counts learned from
  the **TRAIN split only** (the locked test split is never read) of the bench
  corpus and the generated corpus.  Surface variants are learned by aligning
  train paraphrases with their canonical gold (`named->called`,
  `having->with`, `monsters->enemies`); an alignment pair is trusted only
  when the surface word is *unknown* and the canonical word *known* - the
  positional noise that once "learned" `called->to` is filtered out.

`next_concept_stats()` computes the same metrics the old neural section
reported (mean NLL, perplexity over next-word prediction) - but from the
explicit bigram graph: inspectable, reproducible, offline, no torch.  The
word graph also carries **corpus co-occurrence edges** (counted over both
sides of the train pairs - the first field report showed `edges: 0`, a bag
of words, not a world model); `neighbours(word)` reads them back.

### 2. APL detection keys (nlcl/kb/apl_keys.tsv)

English math words mapped to APL notation - the closed KEY SET the graph
uses to recognize SOLVE questions:

    sum -> +/v      average -> (+/v)÷⍴v     maximum -> ⌈/v     iota -> ⍳n ...

Every row is **dry-run validated against the array kernel** (nlcl/minipl.py,
probe vector `3 5 8` / count `5`) before it is accepted, and a word the
command parser already owns is refused outright (`mean` is a DEFINE grammar
word - the key that would hijack it is skipped, never guessed).  The keys
load into the solver's taught vocabulary at import, so they persist across
sessions:

    > what is the maximum of 3 7 2
    understood as: SOLVE(array, ⌈/3 7 2)
    = 7

### 3. Generation, prediction, search (the agent loop)

* **The generator** walks the graph backwards: surface variants, prefixes
  and connectors are sampled from what the train split actually showed, and
  every row comes with its canonical gold label.  `generate_solve()` also
  emits SOLVE questions from the APL keys *with their closed-form answers*,
  which the cycle verifies end-to-end.
* **Prediction**: a candidate path (rules to learn, rules to quarantine) is
  scored by *dry-run measurement* on probe sentences - the agent predicts
  its own paths by simulating them, not by guessing.
* **Search**: `beam_search` expands the top-k paths by predicted gain, and
  the **gate** (core accuracy must not drop, silent errors must not rise,
  the word set must improve, every enabled user module must still pass)
  decides what survives.  Only a path that passes is applied.
* **Application**: the winning path is committed through the same atomic
  machinery the autopilot uses (rules.tsv / quarantine.tsv / params.json,
  backup + history + rollback).

One cycle (`python -m nlcl auto agent` / `:auto agent`):

    probe hardware -> graphs -> generate labelled sentences -> measure baseline
    -> reflective audit (generator hygiene, solve forensics) -> enumerate
    candidate actions -> predict (measure) -> beam search -> gate -> commit
    the best path -> verify the APL keys -> self-repair check

### Reading the cycle output

A healthy cycle prints roughly this - and every number has a meaning:

    hardware: 8 cpu, ... MB free, load ..., disk ... GB     the plan sized itself to this machine
    graphs: words 896 ... sentence ... next-concept ...     the graphs rebuilt deterministically (same numbers every run)
    generated 49051 sentences ... 6 fail (6 distinct words)   the agent's own training data; the fails are paraphrase gaps
    baseline: core 0.8067 ... words 0.9999                    the gate's reference numbers (nothing may make these worse)
    apl keys: 12/12 ...                                      every APL-key question reproduces its closed-form answer
    beam search: N path(s) explored, best has M action(s)     what survived the search and the gate
    self-repair: all tests green - nothing to repair           the code plane: the unit suite passes, nothing to patch

When a line shows a **zero**, the cycle now says *why* right there:

* `beam search: 0 path(s) explored ... - no candidate actions were built
  for the failing words` - every failing word was already canonical (a rule
  `x -> x` is meaningless), so there was nothing to learn;
* `... - the measurement passes consumed the time budget before the search
  could start` - the scoring/gate passes used the whole budget, so the search
  was starved; the search now always keeps a one-minute slice of the budget
  for itself (it can no longer be starved to zero by its own gates);
* `self-repair: the test run itself failed (exit N) without printing any
  FAIL/ERROR - stderr tail: ...` - the suite never ran (broken discovery,
  import error, crash); the tail is printed so it can be fixed.  This is
  reported instead of the old, misleading `0 failing test(s)`.

A quiet cycle is the steady state: **when nothing is broken, the agent
changes nothing** - autonomy here is gated by measurement, not by the urge
 to act.  Give it something real to do (see "when does the agent act", below).

### 4. Self-repair (the code plane)

`self_repair()` (also `:auto selfrepair`, `python -m nlcl agent selfrepair`)
is the answer to the old diagnosis line *"Code is never changed
automatically"*.  The agent now **can** change its own Python source - but
only through the gate:

1. run the unit suite; green means done;
2. for each candidate patch group (from an LLM backend, or the offline
   *restore* family - files the agent itself patched earlier, restored):
   apply it to a **copy** of the tree and run the tests **on the copy**;
3. a patch is committed only if the tests go **green there**: the touched
   originals are backed up to `nlcl_auto/code_backups/NNNN/`, the change is
   recorded in `nlcl_auto/code_patches.jsonl`, and `:auto rollback code`
   restores it;
4. a patch that fails the gate is discarded - the live tree is never left
   failing its own tests.

Offline without a backend the agent will not invent code edits: only the
verifiable restore family is available (plus whatever the developer points
`:fix` at, which is auto-approved now).  With a backend configured the
fixer proposes search/replace patches that still must pass the same gate.

`run_tests()` runs the suite through `unittest discover`; the command adapts
to the tree (`-t .` when `tests/__init__.py` exists, plain discovery
otherwise), so a green suite is *seen* as green from any layout.

### 5. The developer dialog (hear)

`hear()` (`python -m nlcl agent hear '...'` / `:auto learn '...'`) is how the
agent **learns what the developer says and writes it into the domain
itself** - no human edits kb files:

    python -m nlcl agent hear 'learn word "zap" means delete'
    python -m nlcl agent hear 'learn word critter is a kind meaning enemy'
    python -m nlcl agent hear 'learn apl key "sigma" is +/v'

Discipline, in order:

1. **parse** - deterministic patterns, no model, no guessing; a class left
   unsaid is inferred from the target ('means delete' can only be a verb);
2. **validate-before-accept** - the word must be new, not a command word, its
   target a real member of the named class, and probe sentences the agent
   *itself* generates must come out right under the candidate fact;
3. **the test gate** - the unit suite must stay green with the fact on disk,
   else the write is rolled back atomically;
4. **commit** - `nlcl/kb/lexicon/<cls>.tsv` or `nlcl/kb/apl_keys.tsv` gets the
   row, the previous file content is backed up to
   `nlcl_auto/kb_backups/NNNN/`, the learning is journalled in
   `nlcl_auto/kb_patches.jsonl`, and `python -m nlcl agent rollback kb` /
   `:auto rollback kb` undoes it.

Refusals always carry a reason (`already knows 'foe' (kind -> enemy)`,
`'five' is a command word - teaching it would hijack the grammar`, `the
notation does not evaluate: ...`).  A sentence the agent already understands
comes back as `understood`, not `learned` - it never rewrites knowledge it
has.

### 6. The reflective audit (audit)

`audit()` runs from **every cycle** (and standalone: `python -m nlcl agent
audit` / `:auto audit`) - the agent inspects its own products:

1. **word graph** - corpus edges must exist;
2. **generator hygiene** - a large generation sweep (in the tree's own
   interpreter, self-contained so it also runs on older trees) hunts entity
   names that collide with words the agent knows - `five`, `made`, `menu` -
   the first field report's 6 self-breaking sentences.  Found, the agent
   **writes the name-taboo cure into its own Python source** through
   `apply_own_patch` - the same test gate as self-repair: the patch lives on
   a copy of the tree until the suite is green there, then commits with
   backup + journal + rollback.  The replacement source is taken from the
   live methods, so the cure it applies to an older tree is exactly the code
   it runs on itself;
3. **solve plane** - every generated APL question must reproduce its
closed-form answer, and every failure carries full forensics (word,
notation, reason, expected, got) - never a silent skip.  The field report's
`11/12` was an `n` placeholder left unsubstituted on the verification path
(`⍳n` does not evaluate); it is fixed and the audit keeps watch for the
class.

### When does the agent act?

* **Learning plane** - any generated sentence that scores wrong and whose
  failing word has a learnable target becomes a candidate rule; the beam
  search + gate commit it (`committed: +N rule(s) ...`).
* **Code plane** - `self_repair` acts only when a test actually fails, and
  only with a patch that makes the suite green on a copy first.
* **Rollback** - `python -m nlcl agent rollback` / `:auto rollback code`
  undoes the last committed code patch; `rollback kb` undoes the last
  learned kb row; `python -m nlcl agent status` shows the patch count.

## The developer's "approve everything" (safe auto-approve)

* `Session(auto_yes=True)` is the new default: vocabulary proposals,
  teaches, and `:fix` flows apply without a confirmation round (they are
  dry-run validated and reversible anyway).  A below-threshold reading is
  executed **with a note** (`auto-approved below-threshold reading ... -
  rewrite it if this is not what you meant`), and `--confirm` /
  `auto_yes=False` restores the asking behaviour.
* Destructive file-system intents keep their confirmation gate **regardless
  of auto_yes** - that is what makes the auto-approve "safe".

## Files

| File | Role |
|---|---|
| `nlcl/agent.py` | the agent: graphs, generator, APL keys, beam search, cycle, self-repair, developer dialog, reflective audit |
| `nlcl/kb/apl_keys.tsv` | the APL detection keys (validated at load; grown by `hear`)|
| `tests/test_agent.py` | 36 tests: keys, recognizer, generator, beam search, cycle, self-repair, cycle diagnostics, developer dialog, reflective audit |
| `nlcl_auto/kb_patches.jsonl` | journal of everything the agent learned from the developer (rollback_kb restores) |

Retired: `nlcl/concept.py`, `concept_model.pt`, `concept_bench.pt` and
`tests/test_concept.py`.  The `concept` CLI and `:concept` REPL command
still work - they now run the graph recognizer.
