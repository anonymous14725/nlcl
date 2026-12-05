# Grammar-graph holdout 3 (pre-registered, NOT implemented)

Families the holdout-2 probe (2026-12-05) showed the graph does not catch yet.
This file is the commitment for the NEXT round of work on the grammar layer:
none of these sentences may be used to tune a rule before the rule family is
written down here first, and each fix must stay class-level (word classes and
guards, never these wordings).  Nothing below is implemented in v3.

## F1 - postposed particles (arithmetic)

`cut blower speed down by 20` -> expected `ADD -20 speed` (v3 produces the
silent wrong prop `speed_down`; preposed `cut down X by N` already works).
Class-level shape: the property slot must refuse the particles
(`\b(?:up|down)\b` excluded from `p`), so the particle binds to the verb no
matter its position.

## F2 - MOTION without comparator (conditions)

`when health passes 9, destroy it` -> expected `health > 9`.  Class-level
shape: MOTION verbs of the "rising" half (climb/jump/grow/exceed/pass/rise)
before a bare number mean `>`; the "falling" half (dip/sink/slide/plummet/
plunge/descend) before a bare number means `<`.  Guards: the value must be
numeric, the property must be a real property of the behaviour's target.

## F3 - comparator before a property name (conditions)

`when temperature climbs over threshold, print 'ALERT'` -> expected
`temperature > threshold` (v3 leaves the clause unrewritten and downstream
silently creates a `temperature_climbs` glue property - the health_drop bug
family, seen in the python monitor domain during cross-domain validation).
Class-level shape: extend `cond_motion`'s lookahead from
numbers/`zero`/`the` to also accept a bare identifier that is a real property
of an entity in scope.  The lookahead guard stays - it exists so that
`the hero goes under a bridge` is never rewritten.

## F4 - stacked hedges (modal-adjective)

`the griffin wants to be very very quick` -> expected
`SET griffin fuzzy(quick, very)`.  v3 keeps the silent `wants` glue mis-parse.
Class-level shape: allow repeated hedge words in the hedge slot
(`{_HEDGE}(?:\s+{_HEDGE})*`), collapsing to the strongest hedge.

## F5 - arithmetic/naming/creation verbs inside `every`/`when` do-clauses

`every 500 ms, hike leds by 1` -> v3 raises an open error (`unknown action`),
so no wrong code is produced, but the generalization is missing.  Expected:
the do-clause path consults the same fallback as plain clauses.  This is an
integration point change (behaviour parsing), not a new rule, so it gets its
own regression set for the do-clause shapes of every existing rule family.

## Discipline (unchanged)

* benchmark corpus and locked test split stay untouched while writing these;
* every fix is over word classes with slot guards - a fix that only makes the
  sentence in this file pass is a failed fix;
* `python -m nlcl.bench` before and after, numbers reported as measured;
* the holdout-2 probe sentences that are already regression tests
  (GrammarHoldout2Fixes) must stay green.

## Postscript (v4, 2026-12-05)

All five families are now implemented, class-level, measured before and after:

* F1: `_r_arithmetic` gained an optional postposed-particle group and its
  property slot refuses the particles; `increase`/`decrease` joined the verb
  classes (canonical members); the wordish detector now sees glue inside the
  ACTION_NOW `__act__` wrapper (`speed_down`) and `PARTICLES` entered
  `wordish_key`.
* F2: `cond_motion` learned the rising/falling halves (MOTION_RISE/MOTION_FALL)
  + bare number -> `over`/`under`, guarded by `_real_prop` (a real property of
  an entity in scope; dotted `monitor.threshold` heads must resolve).
* F3: `_COND_MOTION_PROPVAL` - comparator + bare identifier is rewritten only
  when the identifier is a real property in scope ('the hero goes under a
  bridge' still never rewritten; pinned by a guard test).
* F4: the modal-adjective hedge slot takes a stack
  (`{_HEDGE}(?:\s+{_HEDGE})*`) collapsed to the strongest member
  (`_strongest_hedge`, fuzzy hedge exponents, ties keep the first word).
* F5: `_action` retries through `grammar.rewrite` before raising
  'unknown action' - the do-clause path now consults the same fallback as
  plain clauses.

Measured (nothing tuned to any sentence in this file):

* tests: 256 green (was 240; +16 in `GrammarHoldout3Fixes`, incl. do-clause
  shapes and refusal guards); GrammarHoldout2Fixes stays green.
* bench: accuracy 0.7365 untrained / 0.7605 trained, silent 0.2446 / 0.1304,
  nonsense 1/17 and 13/17 - identical to v3.
* domain probe: 5/5 families behave as pre-registered (v3: 0/5); pinned as
  `nlcl/selftest.py` (`python -m nlcl.selftest`, exit 0), green across
  PYTHONHASHSEED 0/1/7.
* holdout-2 rerun: 21 caught / 1 pattern-knew / 2 miss (v3: 18/1/5; A4, C7, L2
  now caught).  The two remaining misses are honest: L1's pattern-layer `wants`
  glue (needs a refuse-don't-execute integration change - holdout-4 material)
  and S4 (out of scope by design).
* cross-domain: 11/12 novel-vs-canonical builds byte-identical, incl. the two
  declared v3 gaps (F3 monitor, F5 hardware timer); the os pair differs only
  in echo lines that quote the user's step wording.
