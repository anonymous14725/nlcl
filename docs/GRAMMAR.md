# The grammar-graph layer: vocabulary + rules instead of one pattern per phrasing

`nlcl/grammar.py` - the author's idea, implemented:

> keep a set of words and parse by walking a graph of grammar rules over them, so that
> sentences whose wording was never seen - but whose words are known and whose class-path
> through the graph is valid - still parse correctly and get their code written, instead of
> being memorised pattern by pattern.

## How it works

Two ingredients:

1. **A vocabulary.** Word classes, each checkable at runtime:
   * closed function-word classes live in `grammar.py` (MODAL `wants/needs/must...`,
     BE `be/become/reach...`, NAMING `dub/known...`, INCREASE `boost/bump...`,
     DECREASE `cut/trim...`, MOTION `falls/dips/sinks...` for conditions,
     hedges `a bit / a tad / very / ...`);
   * content classes come from the data that already exists: module kinds and
     suggested properties, the lexicon TSVs, fuzzy adjectives, entity names in the state.
2. **A rule graph.** Each rule is a path over the classes that maps a whole clause family
   to the *canonical phrasing the pattern frames already understand*:

   | rule (class path) | canonical | example |
   |---|---|---|
   | TARGET MODAL BE HEDGE? ADJ | `make TARGET ADJ` | "knight wants to be fast" |
   | TARGET's PROP MODAL BE VALUE | `TARGET's PROP should be VALUE` | "knight's health wants to be 5" |
   | PROP of TARGET MODAL BE VALUE | `the PROP of TARGET should be VALUE` | "the speed of knight needs to be 6" |
   | the PROP MODAL BE VALUE | `set the PROP to VALUE` | "the button text needs to become 'Go'" |
   | NAMING it/as NAME | `rename ... to NAME` | "knight is known as sir" |
   | INCREASE/DECREASE ... by N | `increase/decrease ... by N` | "boost knight health by 5" |
   | PROP MOTION COMPARATOR N (conditions) | `PROP COMPARATOR N` | "when health falls under 2" |
   | `slow/speed ... down/up` (actions) | `make ... slower/faster` | "slow it down" |
   | SHELL_CREATE folder/file... (os steps) | `make ...` | "produce a folder called logs" |

   The graph never invents IR: the canonical sentence is re-parsed by the normal frames,
   so every domain (python, app, js, cpp, 3d, cad, embedded, hardware, os) generates from
   it exactly as before. Nothing downstream changed.

## When it runs (and when it never runs)

The pattern frames always run FIRST. The grammar graph is consulted only when their
reading is **doubtful**:

* the clause raised an error or produced no ops, or
* a SET op carries keys that are not real properties but class glue glued together -
  `wants`, `health_wants`, `boost_health_by` - or a value that is modal glue
  (`armor = "needs to reach 9"`). That is the classic *silent* mis-parse family
  (the `health_drop` bug was `health_falls < 2`).

Consequences:

* **zero regression by construction** - anything the frames already read correctly is
  never re-read (tests parse 13 control sentences with the layer on and off and require
  identical ops; the full suite and the benchmark numbers confirm it);
* if the graph has no valid path (guards fail: unknown target, adjective the KB does not
  know, too many words), the original reading stands - the layer never guesses.

## Why this is the anti-over-fitting answer

The earlier failure mode was: a new phrasing appears -> a new hand-written regex is added
for that exact sentence -> the benchmark sentence passes, nothing else learned. The graph
inverts that: the rule is over **classes**, so the whole family works at once
("the fan wants to be a wee bit quieter" was never written down anywhere; it parses because
`fan` is an entity, `wants to be` is MODAL+BE, `a wee bit` is a hedge, `quieter` is a
comparative). Word-level knowledge still enters through the *existing* channels (lexicon
TSVs, `define`/`learn_word`, `words.tsv`) - the grammar structure itself stays fixed.

The same principle gates the **autopilot** (step 5 of a cycle, `grammar.constrain`):
an induced rule may only map a word to a *canonical* word (a class member or vocabulary
target). Rules whose target is a phrase or an unknown word are refused before the gate -
learning may extend the vocabulary inside the classes, never paste sentence fragments over
the grammar.

## Evidence and discipline

* `bench/GRAMMAR_HOLDOUT.md` - the holdout sentences were fixed BEFORE the rules were
  written (each one fails or mis-parses with the grammar off; that gap is reproduced in a
  test);
* `tests/test_grammar.py` - holdout assertions, unseen paraphrases from the same classes
  (generalization), control sentences (grammar on/off must be identical), shell cases,
  cross-domain codegen (python `value`, app `text`), and the learning-gate unit tests;
* the locked test split of the benchmark was not consulted while writing the rules;
  `python -m nlcl.bench` numbers are reported as measured.

## Limits (honest ones)

* the fallback repairs **detected** doubt (errors, glue keys). A mis-parse that produces a
  *plausible* property (no glue, no error) is still out of reach - that is what the
  benchmark's silent-error metric and the calibration are for;
* clause length is capped (12 words) and every rule guards its slots, so long or
  half-grammatical input returns None rather than a guess;
* the shell rules cover creation verbs only; the shell frames themselves stay
  pattern-based.

## v3 (2026-12-05): what the holdout-2 probe found and fixed

A second, *post-hoc* holdout (24 never-tested sentences written after v2 shipped;
`download/GRAMMAR_HOLDOUT2.md` in the delivery, none of its sentences are in this
repo's corpus/tests) confirmed the class-level generalization (17-18/24 caught,
cross-domain code byte-identical for game/python/cpp/app) and found two defects,
both fixed at class level in `grammar.py`:

1. **`_r_arithmetic` particle binding + non-determinism.**  The word-class joins
   were interpolated without parentheses, so the optional particle bound to the
   *last* alternation word only, and the tie order of same-length words came from
   set iteration (PYTHONHASHSEED): `jack up the hulk armor by 2` parsed correctly
   or mis-parsed 50/50 across processes.  Fixed by parenthesising the class joins
   and making `_cls` / `_MOTION_RE` tie-break alphabetically.  No corpus or test
   sentence used verb+particle, which is why 234 green tests never saw it.
2. **`_r_attr_modal` unguarded value slot.**  Any text was accepted as the SET
   value, so an unknown adjective (`wants to be armored`) became a fake
   `to_armored` property instead of a refusal.  Fixed with `_valueish` (number,
   quoted string, or known colour); the layer now refuses - it never guesses.

Tests: `tests/test_grammar.py::GrammarHoldout2Fixes` (preposed particles for every
class verb, a subprocess test pinning PYTHONHASHSEED-independence, `_cls`
determinism, refusal semantics, accepted value shapes).

Two integration gaps the probe also exposed are **declared, not fixed** (they
need their own pre-registered holdout first - `bench/GRAMMAR_HOLDOUT3.md`):

* arithmetic/naming/creation verbs inside `every ...` do-clauses are not routed
  through the fallback (`every 500 ms, hike leds by 1` -> open error, no wrong
  code is produced);
* `cond_motion` only rewrites when the comparator is followed by a number
  (`climbs over threshold` - comparator before a property name - stays
  unrewritten and can become a silent `temperature_climbs` glue property
  downstream).
