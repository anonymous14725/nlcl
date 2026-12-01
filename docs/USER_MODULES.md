# Writing your own NLCL module (in English)

A module is **data, never code**: kinds, properties, other names for them, output templates and tests.
You describe it in English; NLCL writes a readable file you can edit and keep in git; NLCL then trains and
tests it. **A module is only loaded after it passed the gate for exactly its current file.**

```
nlcl_modules/<name>/module.toml   the spec (source of truth)      NLCL_MODULES_DIR overrides the folder
nlcl_modules/<name>/lexicon.tsv   rewrites learned by training
nlcl_modules/<name>/tokens.tsv    word counts of the tokenized corpus
nlcl_modules/<name>/status.json   draft | trained | passed | failed | stale, metrics, spec hash, enabled
```

## Life cycle

| step | command | what it does |
|------|---------|--------------|
| 1 | `:module new valves` | writes a skeleton |
| 2 | `:module say <sentence>` | edits the spec from one English sentence (see grammar) |
| 3 | `:module check` | static validation (names, protected words, paths, templates) |
| 4 | `:module train [sentences=N epochs=N tokenize=N dev=N noearly]` | tokenizes the corpus, then trains in full epochs |
| 5 | `:module test` | the gate (below); writes `passed` or `failed` |
| 6 | `:module enable` | refused unless step 5 passed for the **same** spec hash |

`:module list | show | disable | remove NAME` manage modules. Editing `module.toml` after step 5 makes the status
`stale`: the module is not loaded again until it is trained and tested again.

## Sentences understood by `:module say`

```
a kind called valve with properties pressure and open          (defaults: "pressure 5")
valve is also called tap, faucet                               kind synonyms
tap and faucet are other words for valve
property pressure is also called psi                           property synonyms
for each valve write file valves/{ident}.json with "{props_json}"
for module write file summary.md with "{count} things: {entities}"
test "create a valves valve called v1 with pressure 5" expects v1.kind=valve, v1.pressure=5
test "set the psi of v1 to 9" after "create a valves valve called v1" expects v1.pressure=9
title "Valve network"      keywords valve, pipe      aliases valve system
```
Expectations: `name.kind=x`, `name.domain=x`, `name.prop=value`, `name.exists`, `!name`.
Template placeholders: `{name} {ident} {class_name} {kind} {props_json} {prop:pressure} {module} {project}
{entities} {count}`. Anything else is rejected.

## Training: 1 000 000 sentences, then full epochs

* `corpus()` streams unique labelled sentences (create, create with a property, set, delete, rename) from your
  kinds, synonyms and properties. About 70 % of the phrasings are used for training, the other 30 % **only for
  testing**, so the held-out score is on wordings training never saw.
* `tokenize` (default 1 000 000) pushes that many sentences through the NLCL tokenizer and writes word counts to
  `tokens.tsv` (measured here: 50 000 sentences in 1.4 s, so about half a minute for a million).
* Each **epoch** = fresh training sentences (`sentences=`, default 2000) -> rule induction + weight fit -> score on a
  fixed held-out set. The best epoch is kept. Training stops after 2 epochs without improvement (at least 3 epochs);
  `noearly` runs exactly `epochs=` epochs. Rules learned are saved in `lexicon.tsv`.
* The cost is the evaluation (about 70 sentences/s), which is why epochs use a sample of the corpus.

## The gate (`:module test`)

Run in the production configuration (pretrained KB + your synonyms + learned lexicon). All must hold:

1. The spec is valid and has at least 3 tests, and **every test passes**.
2. Held-out accuracy >= 0.90 on 1000 unseen phrasings and silent-error rate <= 0.05 (deterministic on re-run).
3. **No core regression**: accuracy on the built-in held-out benchmark may not drop more than 0.005 with your
   module installed (this is what would have caught `start -> run` breaking "when started").
4. Build check: every kind builds, output paths are safe, no placeholder is left unfilled.

## Sandbox

* No code of a module is executed; templates are filled by plain substitution.
* Output paths: relative, only letters/digits/`./_-{}`, no `..`; re-checked after substitution (a hostile entity
  name cannot escape the build folder). At most 64 kinds, 32 properties per kind, 400 synonyms, 32 outputs,
  20 000 characters per template.
* A module cannot take a built-in module name, and cannot give a new meaning to a word NLCL already uses: core verbs,
  other modules' kinds, and every word the parsers use in their patterns (start, changes, pressed, called, with ...).
* Module files are only read from the module folder.

## Limits (be aware)

* The gate certifies the phrasings in the generated corpus plus **your tests**. Add a test for every way you will
  really talk (e.g. a property placed before "in valves"); the demo module did misread
  "create a faucet called main with psi 40 in valves" (value lost, weight 0.54) until a test covers it.
* Training saves learned *rewrites* only; the fitted weight parameters are not stored per module.
* Other languages: not implemented. The intended design is a translation layer that turns the sentence into standard
  English, shows it for confirmation, and then runs the same deterministic parser.
