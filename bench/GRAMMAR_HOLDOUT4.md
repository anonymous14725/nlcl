# Grammar holdout 4 (pre-registered, NOT implemented)

Gaps the holdout-2/3 rounds left open, written down BEFORE any fix, same
discipline as GRAMMAR_HOLDOUT3.md: class-level shapes only, never these
wordings; benchmark corpus and locked test split untouched; bench before and
after; GrammarHoldout2Fixes/GrammarHoldout3Fixes stay green.  Nothing below is
implemented in v4.

## G1 - wordish SET keys must be refused, not executed

`griffin wants to be armored` -> the pattern layer produces a SET whose key is
grammar-class glue ('wants'); the graph correctly refuses to canonicalise it
(v3's _valueish guard), but the reading is then EXECUTED silently - the glue
property lands in state.  Expected: when the wordish detector trips and no
graph path re-reads the clause, the clause is rejected with an explicit error
('could not understand ...') instead of executing the glue.
Class-level shape: an integration change in the parse pipeline - wordish SET
keys behave like every other doubtful reading: re-read, else refuse.
Guards: keys that ARE real properties (entity props / known_props) never trip;
glue inside the ACTION_NOW '__act__' wrapper is checked the same way (v4
already detects it - executing it must stop too).

## G2 - naming verbs inside do-clauses

`when the game starts, nickname the knight sir` -> the do-clause path raises
'unknown action': RENAME is a frame (whole-clause) but not an ACTION, and no
grammar rule maps NAMING verbs onto an action shape.  Expected: the do-clause
path understands renaming (or refuses with a precise message).  Class-level
shape: either a rename action op, or _r_dub generalized into the action path -
never a wording-specific rule.

## Out of scope (deliberate, unchanged)

* `build a zip of the folder logs` (holdout-2 S4): shell verbs with an 'of'
  phrase stay outside the graph's scope by design.
