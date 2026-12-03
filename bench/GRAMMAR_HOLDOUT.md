# Grammar-graph holdout (pre-registered)

Sentences that test the grammar fallback layer (`nlcl/grammar.py`) **before** it existed.
They were picked by probing the *pattern* parser (scripts/probe_grammar_gap.py, 2026-12-03):
every sentence below either fails, or parses to a silently wrong IR (a fake property such as
`wants`, `health_wants`, `health_falls`, `known`, `boost_health_by`).

This file is the commitment: the grammar layer must make these parse to the expected IR,
and must NOT change the CONTROL sentences (which the pattern parser already handles).
None of these sentences appear in the benchmark corpus; the locked test split was not
consulted while writing the grammar rules.

## Holdout sentences (pattern parser fails / mis-parses today)

| # | domain | sentence | expected IR |
|---|--------|----------|-------------|
| H1 | game | `knight wants to be fast` | SET knight fuzzy(fast) |
| H2 | game | `the lamp wants to be a bit brighter` | SET lamp relative(brighter, a bit) |
| H3 | game | `knight needs to become stronger` | SET knight relative(stronger) |
| H4 | game | `knight's health wants to be 5` | SET knight health=5 |
| H5 | game | `knight's speed needs to equal 7` | SET knight speed=7 |
| H6 | game | `the speed of knight needs to be 6` | SET knight speed=6 |
| H7 | game | `dub it knight` | RENAME -> knight |
| H8 | game | `knight is known as sir` | RENAME knight -> sir |
| H9 | game | `boost knight health by 5` | ADD 5 to knight.health |
| H10 | game | `cut knight health by 5` | ADD -5 to knight.health |
| H11 | game | `when health falls under 2, destroy it` | behaviour: health < 2 -> destroy |
| H12 | game | `when health dips below 2, destroy it` | behaviour: health < 2 -> destroy |
| H13 | game | `when health goes under 3, destroy it` | behaviour: health < 3 -> destroy |
| H14 | game | `when health sinks below 1, destroy it` | behaviour: health < 1 -> destroy |
| H15 | python | `the value of counter wants to be 10` | SET counter value=10 (python codegen) |
| H16 | app | `the button text needs to become 'Go'` | SET button text='Go' (app codegen) |
| H17 | os | `produce a folder called logs` | make_dir logs (shell frame) |
| H18 | os | `generate a file called out.txt` | make_file out.txt (shell frame) |

Probe evidence (pattern parser, grammar disabled):
`knight wants to be fast` -> `{"wants": "be fast"}` (fake property, silently executed);
`knight's health wants to be 5` -> `{"health_wants": 5}`;
`when health falls under 2` -> condition `health_falls < 2` (the health_drop bug family);
`knight is known as sir` -> asked (not understood);
`boost knight health by 5` -> asked;
`produce a folder called logs` (shell) -> not understood, script stops.

## Control sentences (grammar must not touch them)

`make knight fast`, `set knight health to 5`, `rename knight to sir`, `add 5 to knight health`,
`increase knight health by 5`, `when health drops below 2, destroy it`,
`make a folder called logs` (shell), `knight needs to be fast` (already normalised by the
pattern layer's own phrasing rules). With grammar on and off these must produce identical ops.

## Anti-overfitting discipline

* the rules use word CLASSES (modals, hedges, motion verbs, arithmetic verbs), not these
  sentences; any other wording from the same classes must work (spot-checked in tests
  with paraphrases that are not in this list, e.g. "the fan wants to be a wee bit quieter");
* the benchmark's locked test split was not opened while writing the rules;
* `python -m nlcl.bench` runs before and after the change - the core numbers are reported
  as they come out, whatever they are.

## Result (2026-12-03, after implementation)

* all 18 holdout items parse to their expected IR (tests/test_grammar.py);
* unseen paraphrases from the same classes parse too (GrammarGeneralization);
* 13 control sentences: identical ops with the layer on and off (GrammarControls);
* benchmark, per sentence (scripts/grammar_zero_regression.py): 184 test sentences,
  124 right with the grammar ON, 124 right OFF, **0 per-sentence differences**;
* headline numbers unchanged: nlcl-untrained 0.7365 / silent 0.2446,
  nlcl-trained 0.7605 / silent 0.1304. The layer adds generalization outside the
  benchmark distribution; it does not (and was not built to) move the test split.
