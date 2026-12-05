# The agent layer (nlcl/agent.py)

NLCL's autonomous layer. It replaced the retired torch "concept layer"
(a next-token transformer whose benchmark section was literally called
`next_concept_graph`) with a **deterministic graph**, and upgraded the
autopilot from *"improves its own rules"* to a self-centred agent that
**graphs words and sentences, generates its own training data, predicts its
own paths, searches them, and applies the best one to itself**.

    python -m nlcl agent graph|recognize|cycle|selfrepair|rollback|selftest|demo|status
    python -m nlcl concept "please spin up a game villain called gafolog"   # same CLI, graph recognizer

## The four pieces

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
explicit bigram graph: inspectable, reproducible, offline, no torch.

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
    -> enumerate candidate actions -> predict (measure) -> beam search
    -> gate -> commit the best path -> verify the APL keys -> self-repair check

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
| `nlcl/agent.py` | the agent: graphs, generator, APL keys, beam search, cycle, self-repair |
| `nlcl/kb/apl_keys.tsv` | the APL detection keys (validated at load) |
| `tests/test_agent.py` | 21 tests: keys, recognizer, generator, beam search, cycle, self-repair (in a sandbox) |

Retired: `nlcl/concept.py`, `concept_model.pt`, `concept_bench.pt` and
`tests/test_concept.py`.  The `concept` CLI and `:concept` REPL command
still work - they now run the graph recognizer.
