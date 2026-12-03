# Autopilot: NLCL improving its own rules

`python -m nlcl.autopilot <cmd>` or, inside a session, `:auto <cmd>`.
State lives in `nlcl_auto/` (override: `NLCL_AUTO_DIR`): `rules.tsv`, `quarantine.tsv`, `params.json`,
`words.tsv` (your new words), `history.jsonl`, `backups/`, `diagnosis.md`.

## What it may and may not change

| may change (data) | never changes |
|---|---|
| `rules.tsv` - word/phrase rewrites it learned | any Python source file (tested: a hash of every `.py` file is identical after a cycle) |
| `quarantine.tsv` - rules (also built-in lexicon rows) it switched off | the labels used to judge itself |
| `params.json` - weight overlay refitted on the same evidence | files outside `nlcl_auto/` |

A code defect is only **diagnosed** (`:auto diagnose tests` -> failing tests, the rules involved, last cycle) into
`diagnosis.md`. Fixing code stays with a human or the existing `fix` flow, which asks before it writes.

## One cycle (`:auto cycle [minutes=N] [force]`)

1. **Probe the hardware**: CPUs, free RAM, load, free disk. Workers = CPUs-1 (at most 16), at most one per ~400 MB of
   free RAM. A speed calibration measures sentences/second/worker *now*; dev and training sentence counts are sized so a
   cycle fits the time budget. Busy machine (load > 0.7 x CPUs), < 600 MB RAM or < 1 GB disk -> it waits (`force` overrides).
2. **Measure** a baseline: the built-in held-out benchmark + a fixed held-out set of word-sentences.
3. **Convert words to sentences**: every word with a known meaning (lexicon, module kinds, your `words.tsv`) becomes labelled
   sentences, round-robin so each word gets its share; the stream is lazy, so a million words are never held in memory.
   Labels are always read with the *clean* configuration (built-in lexicon only), otherwise a rule that changes what
   "enemy" means would change the label too and hide itself. Frames are validated the same way.
4. **Debug its rules**: for failing sentences it removes each rule that could fire; rules whose removal makes the sentence right
   are quarantined if the gate agrees.
5. **Learn**: failing sentences (+ a core mix) -> candidate rules. For a failing word the inventory states the intended
   meaning, so the direct rule (`conjure -> create`) is proposed; induced rules are kept only if they involve a failing word.
   **Grammar gate**: a candidate may only map a word to a *canonical* word (a grammar class member or vocabulary target,
   `grammar.constrain`); rules whose target is a phrase or an unknown word are refused before the gate - learning extends
   the vocabulary inside the classes, never pastes sentence fragments over the grammar (see docs/GRAMMAR.md).
6. **Gate**: the candidate set must fix sentences it was *not* trained on, not lower core accuracy (> 0.002), not raise silent
   errors (> 0.002), not lower word-set accuracy, and every enabled user module must still pass its own gate. A failing set is
   **bisected**: culprits are quarantined, the safe subset kept. Rules that prove nothing (leave-one-out) are pruned.
7. **Commit** atomically with a backup; `:auto rollback` restores the previous state. A record goes to `history.jsonl`.

`words.tsv`: `word<TAB>class<TAB>target` with class `verb|kind|prop|adj`, e.g. `conjure verb create`, `goblin kind enemy`,
`stamina prop health`. A word is only believed after the gate proves it; words without a sentence frame are listed
(`unlabeled_words`) for a human, never guessed.

## Scheduling

`:auto schedule every=12 minutes=20` prints the cron / systemd / launchd / Task Scheduler command. NLCL installs nothing.
`python -m nlcl.autopilot daemon` loops in the foreground (a failed cycle never stops it).

## Benchmark: do the known words execute exactly as meant?

`:auto bench words=N` streams N sentences from every word that has a frame, scores them in parallel and reports accuracy,
silent errors, per-class accuracy and the worst words.

Measured on the 1-CPU / 4 GB development box: 68-130 sentences/s per worker (about 8-15 ms each), so one million sentences
take 2-4 hours there; more CPUs shorten it (parallel scoring is tested for equality with single-process scoring, but
speed-up beyond one worker was not measured here).

## Limits (read these)

* It consolidates and extends meanings you already gave (words with a target); it cannot discover what an unknown word means.
* Template-generated sentences are a regression suite, not a measure of how people really write. Keep growing the
  hand-written held-out corpus (`bench/corpus.py`).
* Only the rewrite rules and the weight overlay are learned; the parser's frames (regexes) do not change themselves.
