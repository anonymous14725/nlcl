# Concept Layer — the "if you can, write it" test

> **RETIRED (this delivery).** The torch concept layer (`nlcl/concept.py`,
> `concept_model.pt`, `concept_bench.pt`) has been removed — together with the
> `next_concept_graph` next-token technology it reported.  Its role (paraphrase →
> canonical NLCL, propose-never-execute, ask-below-threshold, copy-pointer names)
> is now carried by the **deterministic graph recognizer** in `nlcl/agent.py`
> (docs/AGENT.md), which computes the same next-concept statistics from an
> explicit bigram graph instead of a neural model.  This document is kept as the
> historical report of the experiment; the numbers below describe the retired
> implementation.

A practical answer to the challenge: "if you can do it, write it like every other LLM does."
A small transformer **trained from scratch** (no pretrained model of any kind) on NLCL's own conceptual
language, offered as the "statistical front half" of the architecture: exactly what NLCL was always said to lack.

## Design

`nlcl/concept.py` + `nlcl/concept_model.pt`:

- **Architecture**: encoder-decoder transformer, 6 layers (2+2 plus embeddings/heads), d=128, 4 heads,
  ~975k parameters, trained with Adam on CPU (20 minutes).
- **Closed conceptual vocabulary**: only grammatical words with frequency >= 20 in train (177 tokens).
  Invented names and numbers are **never tokens**; the decoder emits pointer tokens `<@i>` meaning
  "copy source token i". An unseen name (`zqxvkbmwrt`) is copied intact without any training, so there is
  no name hallucination.
- **Next-concept prediction**: an autoregressive decoder predicts standard NLCL language. The output is
  always one canonical sentence that the existing rule engine parses and executes.
- **It proposes, it does not execute**: the concept layer never runs anything; it only rewrites a paraphrase
  into canonical form and reports a confidence. Below the threshold the answer is `ask` (a question), not a guess.
  Inference is deterministic (greedy decoding, no sampling, no seed dependence).
- **CLI**: `python -m nlcl concept "sentence"` / `--demo` / `--selftest` (5 pinned train rows, exit 0).
  `python -m nlcl.concept ...` is equivalent.

## Discipline

- Training used **only** the train split; both held-out sets stay locked:
  - official bench corpus: lockbox `a8639957471c..` verified before and after, untouched;
  - generated corpus (`bench/generated/sentences.jsonl`): its test sha256 `61fff875f3f2..` was recorded;
    leakage check: **zero** overlap between bench test sentences and the model's train data.
- The confidence threshold was tuned on the validation slice only (precision-first policy: the highest
  precision with coverage >= 90% -> threshold 0.9, validation precision 1.0).
- The main benchmark was re-run before and after adding the module: 0.7365 / 0.7605 — unchanged.
- The second model (`nlcl/concept_bench.pt`, 247k parameters) was trained only on the same 150 official
  bench train rows (exactly the data the bench's Prolog system sees) to allow an apples-to-apples comparison.

## Results (every number uses the official bench protocol: replay context, execute, compare system signature)

### Generated corpus — 2,878 unseen sentences (train families)

| System | State accuracy | Executed | Executed accuracy | Silent error | Asked | ECE | AUROC |
|---|---|---|---|---|---|---|---|
| Rules only (untrained) | 0.9656 | 2878 | 0.9656 | 0.0344 | 0 | 0.009 | 0.39 |
| Rules + concept layer | **0.9892** | 2848 | **0.9996** | **0.0003** | 30 | 0.022 | **0.998** |

String match of the canonical sentence against gold: 99.0%. Median latency: 19 ms.

### Official bench corpus — 184 locked test sentences (42 intents, multiple domains)

| System | State accuracy | Executed | Executed accuracy | Asked | Nonsense | AUROC |
|---|---|---|---|---|---|---|
| Rules only | 0.7365 | — | 0.732 | — | 1/17 | 0.87 |
| Rules + Prolog (150 rows) | 0.7605 | — | 0.841 | 33 | 13/17 | 0.87 |
| Rules + concept-bench (150 rows) | 0.1377 | 38 | 0.605 | 146 | 16/17 | 0.736 |
| Rules + concept-main (6.6k rows, other corpus) | 0.0659 | 31 | 0.355 | 153 | 16/17 | 0.549 |

## Honest reading — what these numbers say and what they do not

**They say:**
1. **The mechanism works.** A one-million-parameter transformer, trained from scratch, converts 99% of
   unfamiliar sentences to the right canonical form; it is calibrated (ECE 0.022) and its confidence carries a
   real signal (AUROC 0.998).
2. **Its added value is safety, not coverage.** Where the rules already work (96.6%), the concept layer cuts
   silent errors roughly 100x (3.44% -> 0.03%) and raises executed accuracy to 99.96%: it turns mistakes into
   questions. Accuracy +2.4pp; safety x100.
3. **The data regime cannot be bypassed.** With 150 examples, learned symbolic rules (Prolog, 0.7605) crush the
   small transformer (0.1377). Symbolic learning is data-efficient; the statistical model needs a corpus.
4. **Transfer between corpora is zero — and the model knows it.** The model trained on the generated corpus
   *asked* on 153/184 sentences of the official bench instead of guessing (the correct behaviour), and the
   AUROC of its confidence collapses to 0.55 (random): out-of-distribution confidence is meaningless.
   This is the main risk of this architecture.

**They do not say:**
- "Better than an LLM." The corpus is pattern-generated, not open English; it covers 6 grammatical
  families, not the world.
- This test shows the **architecture** (statistical front half + deterministic back half), not product superiority.

## Limitations

- Limited corpus (games, 6 families); a short sentence without context is brittle (confidently wrong at
  0.7-0.88 if the context is dropped — the 0.9 threshold catches most of these, but it is not a guarantee).
- Out-of-distribution over-confidence (an OS sentence scored conf 0.88); the full remedy is OOD detection,
  which this proof of concept does not have.
- Optional dependency on torch (without it the module prints a clear message and the rest of the project works
  untouched; the tests skip).
- Latency is 19 ms/sentence (rules: 0.8 ms) — 24x slower, but still fast.

## Reproduce (Windows)

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m nlcl concept --selftest
python -m nlcl concept --demo
python -m nlcl concept "please spin up a game villain called gafolog"
python -m pytest tests -q
python -m nlcl bench        (0.7365 / 0.7605 — unchanged)
```

Training and evaluation scripts: `scripts/concept_train.py` (generated corpus),
`scripts/concept_train_bench.py` (the 150 official rows), `scripts/concept_rethreshold.py`,
`scripts/concept_eval.py` (`--corpus generated|bench`, `--baseline`, `--weights`).
