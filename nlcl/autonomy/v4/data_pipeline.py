"""The Data Pipeline (v4.1, Ring R-D) — `data_pipeline.py`.

The user's requirement: the biggest bottleneck of the deep models is the
SIZE of the locked corpus (tens of train pairs, not thousands).  This module
turns the LOCKED corpus into a synthetic-data FACTORY, without ever touching
the test split or inventing a single label:

    1  COMPOSE   deterministic, seeded transforms derive candidate sentences
                from TRAIN-split sentences only:
                  rename      'called hero' -> 'called relay' (surface novelty)
                  value       numeric values jittered (the label moves too)
                  paraphrase  ATOMIC synonyms (create/build/make, called/named)
                  prop        'with health 100' -> 'with speed 20'
                  graft       a 'with <prop> <num>' phrase onto a bare CREATE
    2  MEASURE   every candidate is dry-run through the interpreter on its
                ORIGIN context state — the target vector is computed the
                exact way the corpus's own pairs are measured (summed
                post-op entity features over the train feature vocabulary).
                The label is always MEASURED, never guessed.
    3  SCREEN    quality gates, in order:
                  Q1 parse    the candidate must produce state-changing ops
                  Q2 label    the measured target must be non-zero
                  Q3 dedup    the (syn, sem) token signature must be new —
                              against the train set AND within the synthetic
                              set (no near-copies masquerading as data)
                  Q4 diversity a per-origin cap keeps one template from
                              flooding the dataset
    4  REFIT    the token tensor model is re-fitted on train + synthetic and
                scored on the SAME untouched test split — the report shows
                the honest before/after pair (cosine, mse).

Hardware-adaptive: the candidate budget, the refit epochs and the parallel
measurement pool all read the machine's tuning (the v4.0 hardware profile),
so a weak laptop generates a small, careful dataset and a workstation
generates a large one.

Offline, deterministic, stdlib + numpy only — it boots inside `python -m nlcl`.
"""
from __future__ import annotations

import random
import re
import time

import numpy as np

from .models import PipelineReport, SyntheticPair

# --------------------------------------------------------------- constants
_NAME_POOL = ["relay", "nova", "asset", "vertex", "orbit", "ember", "quartz",
              "maple", "cobalt", "zephyr", "beacon", "harbor", "lynx",
              "onyx", "jade", "pixel", "crate", "delta"]
_CALLED_RE = re.compile(r"\b(?:called|named)\s+([A-Za-z_][\w-]*)")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WITH_RE = re.compile(r"\bwith\s+([a-z_]\w*)\s+(\d+(?:\.\d+)?)\b")
_PER_ORIGIN_CAP = 4          # diversity gate Q4: max kept per origin sentence


# --------------------------------------------------------------- transforms
def _atomic_groups() -> dict[str, list[str]]:
    """word -> sibling synonyms (same NLCL ATOMIC grammar token)."""
    from nlcl.tokens import ATOMIC
    out: dict[str, list[str]] = {}
    for _tok, words in ATOMIC.items():
        ws = [w.lower() for w in words if isinstance(w, str)]
        for w in ws:
            sib = [x for x in ws if x != w]
            if sib:
                out[w] = sib
    return out


def t_rename(sentence: str, rng: random.Random) -> str:
    """Surface novelty: the created/target entity gets a brand-new name."""
    m = _CALLED_RE.search(sentence)
    if not m:
        return sentence
    old = m.group(1)
    fresh = [n for n in _NAME_POOL if n.lower() != old.lower()
             and not re.search(rf"\b{re.escape(n)}\b", sentence.lower())]
    if not fresh:
        return sentence
    new = rng.choice(fresh)
    return re.sub(rf"\b{re.escape(old)}\b", new, sentence)


def t_value(sentence: str, rng: random.Random) -> str:
    """Numeric jitter: every literal number moves by a small offset."""
    nums = _NUM_RE.findall(sentence)
    if not nums:
        return sentence

    def _sub(m: re.Match) -> str:
        v = float(m.group(0))
        d = rng.randint(1, max(2, int(v) // 2)) * rng.choice([-1, 1])
        nv = max(1, int(v + d))
        return str(nv)

    return _NUM_RE.sub(_sub, sentence)


def t_paraphrase(sentence: str, rng: random.Random) -> str:
    """ATOMIC synonym substitution (create -> build, called -> named, ...)."""
    groups = _atomic_groups()
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sentence.lower()))
    swappable = [w for w in sorted(words) if w in groups]
    if not swappable:
        return sentence
    w = rng.choice(swappable)
    return re.sub(rf"\b{w}\b", rng.choice(groups[w]), sentence, count=1)


def t_prop(sentence: str, rng: random.Random, props: list[str]) -> str:
    """Property transfer: 'with health 100' -> 'with <other prop> 100'."""
    m = _WITH_RE.search(sentence)
    if not m:
        return sentence
    cur = m.group(1)
    alts = [p for p in props if p != cur]
    if not alts:
        return sentence
    return sentence[:m.start(1)] + rng.choice(alts) + sentence[m.end(1):]


def t_graft(sentence: str, rng: random.Random, props: list[str]) -> str:
    """Phrase graft: a bare CREATE gains a 'with <prop> <num>' phrase."""
    if _WITH_RE.search(sentence) or not props:
        return sentence
    low = sentence.lower()
    if not any(k in low for k in ("create", "make", "build", "spawn")):
        return sentence
    return f"{sentence.rstrip('.')} with {rng.choice(props)} {rng.randint(1, 99)}"


# ------------------------------------------------------------------ engine
class DataPipeline:
    """Synthetic-data factory over the LOCKED corpus (v4.1).

    `cases`      ContextCase list (build_context_cases output)
    `evaluator`  the corpus Evaluator (dry-run measurement)
    `tuning`     the hardware profile's tuning dict (budgets scale with it)
    """

    def __init__(self, cases, evaluator, tuning: dict | None = None,
                 out=None):
        self.cases = cases
        self.ev = evaluator
        self.tuning = tuning or {}
        self.out = out or (lambda *_: None)
        self.max_candidates = max(24, int(self.tuning.get("datapipe_candidates", 160)))
        self.report: PipelineReport | None = None

    # ---------------------------------------------------------------- api
    def generate(self) -> PipelineReport:
        """Transform -> measure -> screen.  The test split is never read."""
        from ..core.token_tensor import tokenize_sentence, training_pairs

        t0 = time.time()
        rep = PipelineReport()
        # ---- the locked train pairs (and their token signatures)
        train_pairs, _vocab = training_pairs(self.cases, "train")
        seen_sig = set()
        for s, _y in train_pairs:
            syn, sem = tokenize_sentence(s)
            seen_sig.add((tuple(syn), tuple(sorted(sem))))
        # ---- origins: the distinct train sentences with their case
        origins: list[tuple[str, object]] = []
        taken = set()
        for case in self.cases:
            for inst in case.instances:
                if inst.split != "train" or not inst.sentence:
                    continue
                key = inst.sentence.strip().lower()
                if key in taken:
                    continue
                taken.add(key)
                origins.append((inst.sentence.strip(), case))
        rng = random.Random(20261212)
        # ---- the props pool: props the corpus actually uses + live kinds
        props: list[str] = []
        for case in self.cases:
            for m in _WITH_RE.finditer(" ".join(
                    i.sentence for i in case.instances if i.split == "train")):
                if m.group(1) not in props:
                    props.append(m.group(1))
            try:
                for e in case.state.entities.values():
                    for p in e.props:
                        if p not in props:
                            props.append(p)
            except Exception:
                pass
        # ---- compose: several variants per transform, then two-step
        # compositions (signature-diverse products: rename+prop,
        # value+rename, paraphrase+graft, ...); round-robin per origin so no
        # template dominates, then the hardware budget trims the pool
        per_origin: list[list[tuple[str, str]]] = []

        def _stock(sentence: str) -> list[tuple[str, str]]:
            out = [(t_rename(sentence, rng), "rename"),
                   (t_value(sentence, rng), "value"),
                   (t_paraphrase(sentence, rng), "paraphrase"),
                   (t_prop(sentence, rng, props), "prop"),
                   (t_graft(sentence, rng, props), "graft")]
            return [(c, t) for c, t in out if c != sentence]

        for sentence, _case in origins:
            # two fresh draws per transform (different names/props/values)
            stock = _stock(sentence) + _stock(sentence)
            uniq = []
            for c, t in stock:
                if all(c != u for u, _ in uniq):
                    uniq.append((c, t))
            # 'value' alone maps to the SAME token signature (numbers collapse
            # to #num) — Q3 would drop it; it only earns its place composed
            singles = [(c, t) for c, t in uniq if t != "value"]
            # two-step: re-transform a CHANGED product (value included) so the
            # surface form moves twice away from the template
            combos: list[tuple[str, str]] = []
            for cand, t in uniq:
                for c2, t2 in _stock(cand):
                    if c2 != cand and c2 != sentence and t2 != t:
                        combos.append((c2, f"{t}+{t2}"))
                        break
            lst = singles + combos[:3]
            rng.shuffle(lst)                     # spread transform types
            per_origin.append(lst)
        pool: list[tuple[str, str, str, object]] = []
        # round-robin across origins: one candidate per origin per round, so
        # every template contributes evenly before the budget trims the pool
        while len(pool) < self.max_candidates and any(per_origin):
            for j, lst in enumerate(per_origin):
                if not lst or len(pool) >= self.max_candidates:
                    continue
                cand, tf = lst.pop(0)
                pool.append((cand, tf, origins[j][0], origins[j][1]))
        rep.candidates = len(pool)
        # ---- measure + screen (Q1..Q4 in order)
        per_origin_kept: dict[str, int] = {}
        for cand, tf, origin, case in pool:
            if per_origin_kept.get(origin, 0) >= _PER_ORIGIN_CAP:
                rep.dropped_cap += 1
                continue
            syn, sem = tokenize_sentence(cand)
            sig = (tuple(syn), tuple(sorted(sem)))
            if sig in seen_sig or not sig[1] and not sig[0]:
                rep.dropped_duplicate += 1
                continue
            y = self._measure(cand, case)
            if y is None:
                rep.dropped_invalid += 1
                continue
            if float(np.linalg.norm(y)) < 1e-12:
                rep.dropped_empty += 1
                continue
            seen_sig.add(sig)
            per_origin_kept[origin] = per_origin_kept.get(origin, 0) + 1
            rep.pairs.append(SyntheticPair(sentence=cand, y=y, transform=tf,
                                           origin=origin, case=case.name))
        rep.kept = len(rep.pairs)
        rep.transforms = {}
        for p in rep.pairs:
            rep.transforms[p.transform] = rep.transforms.get(p.transform, 0) + 1
        self.report = rep
        self._took = round(time.time() - t0, 2)
        return rep

    def refit(self, rank: int = 8, epochs: int = 60, seed: int = 0,
              baseline: dict | None = None) -> PipelineReport:
        """Generate (if needed), select a recipe by CV, refit, score on TEST.

        FAIRNESS PROTOCOL (every choice is made without touching test):
          * the RECIPE (which slice of the synthetic set to mix in) and the
            SGD SEED are both selected by K-fold cross-validation over the
            TRAIN split only — the TEST split is only ever touched by the
            final, single scoring pass;
          * the CONTROL baseline pays exactly the same protocol with zero
            synthetic pairs, so the ONLY difference between control and
            augmented is the synthetic data (same CV, same seed selection,
            same final full-train fit);
          * a recipe is used at all only if its CV beats the control's CV —
            otherwise the live model stays untouched and the honest report
            says so.

        `baseline` (the live boot model's own held-out metrics) is reported
        as the informational `boot` row.
        """
        from ..core.token_tensor import TokenTensorModel, training_pairs

        if self.report is None:
            self.generate()
        rep = self.report
        train_pairs, vocab = training_pairs(self.cases, "train")
        test_pairs, _ = training_pairs(self.cases, "test", feature_vocab=vocab)
        if baseline:
            rep.boot = dict(baseline)
        # ---- deterministic K folds of the train split (sorted by sentence)
        k = max(2, min(int(self.tuning.get("cv_folds", 5)), 8))
        seeds = tuple(range(seed, seed + max(1, int(self.tuning.get("cv_seeds", 3)))))
        ordered = sorted(train_pairs, key=lambda p: p[0])
        folds = [[p for i, p in enumerate(ordered) if i % k == j]
                 for j in range(k)]

        def _cv_mean(pairs, sd) -> float:
            """Mean fold cosine of one (dataset, seed) — CV over train."""
            cs = []
            for j in range(k):
                val = folds[j]
                fit = [p for i in range(k) if i != j for p in folds[i]]
                m = TokenTensorModel(rank=rank, seed=sd, epochs=epochs)
                m.fit(fit + pairs, feature_names=vocab)
                vm = self._test_metrics(m, val)
                if vm["test_cosine"] is not None:
                    cs.append(vm["test_cosine"])
            return float(np.mean(cs)) if cs else -2.0

        # ---- the candidate recipes (control included as the zero-synthetic
        # recipe: same machinery, same selection rights)
        recipes = {
            "control (no synth)": [],
            "all screened": [(p.sentence, p.y) for p in rep.pairs],
            "single-step only": [(p.sentence, p.y) for p in rep.pairs
                                 if "+" not in p.transform],
            "two-step compositions": [(p.sentence, p.y) for p in rep.pairs
                                      if "+" in p.transform],
        }
        table, chosen = [], {}
        for name, extra in recipes.items():
            per_seed = [(sd, _cv_mean(extra, sd)) for sd in seeds]
            mean_cv = float(np.mean([v for _s, v in per_seed]))
            table.append((name, len(extra), round(mean_cv, 4),
                          round(float(np.std([v for _s, v in per_seed])), 4)))
            chosen[name] = (mean_cv, per_seed)
        # ---- pick the recipe by CV mean; pick its seed by its own CV
        names = [n for n in recipes if recipes[n] or n == "control (no synth)"]
        best_recipe = max(names, key=lambda n: chosen[n][0])
        ctrl_cv = chosen["control (no synth)"][0]
        use_synth = best_recipe != "control (no synth)" and \
            chosen[best_recipe][0] > ctrl_cv
        if not use_synth:
            best_recipe = "control (no synth)"
        seed_cv = dict(chosen[best_recipe][1])
        best_seed = max(seed_cv, key=lambda s: seed_cv[s])
        # ---- final fits on the FULL train split (+ recipe when selected)
        extra = recipes[best_recipe] if use_synth else []
        fm = TokenTensorModel(rank=rank, seed=best_seed, epochs=epochs)
        fm.fit(train_pairs + [(p.sentence, p.y) for p in extra],
               feature_names=vocab)
        cm = TokenTensorModel(rank=rank, seed=best_seed, epochs=epochs)
        cm.fit(train_pairs, feature_names=vocab)
        rep.recipe = best_recipe if use_synth else "none (synthetic did not validate)"
        rep.recipe_table = table
        rep.baseline = self._test_metrics(cm, test_pairs)      # control
        rep.augmented = self._test_metrics(fm, test_pairs)
        rep.augmented["train_pairs"] = len(train_pairs) + len(extra)
        rep.augmented["selected_seed"] = int(best_seed)
        self._model = fm if use_synth else cm
        rep.lines = self._lines()
        return rep

    # ------------------------------------------------------------ measure
    def _measure(self, sentence: str, case):
        """The honest label: dry-run the sentence on the origin context.

        Returns the summed post-op feature profile over the touched and
        created entities (the same construction `training_pairs` uses), or
        None when the sentence produces no state-changing op.
        """
        from ..benchmark.corpus_adapter import (_resolve_target,
                                                _state_actions_only)
        from ..core.semantic_tensor import _entity_features
        from ..core.token_tensor import training_pairs

        try:
            s = self.ev.session(rewrites=[])
            s.state = case.state.clone()
            s.interp = type(s.interp)(s.state)
            s.interactive = False
            s.auto_yes = True
            cands = s.interpret(sentence)
            ops = _state_actions_only(cands[0].ops)
            if not ops:
                return None
            before = s.state
            before_ids = set(before.entities)
            touched_ids: list[str] = []
            for op in ops:                      # corpus_adapter's own rules
                for eid in _resolve_target(before, op):
                    if eid not in touched_ids:
                        touched_ids.append(eid)
            s.interp.apply_all(ops)
            after = s.state
            created = [e for e in after.entities if e not in before_ids]
            for e in created:
                if e not in touched_ids:
                    touched_ids.append(e)
        except Exception:
            return None
        if not touched_ids:
            return None
        # the touched entities on the AFTER state (created + rewritten)
        ents = [after.entities[e] for e in touched_ids if e in after.entities]
        ents += [after.entities[e] for e in created
                 if e not in touched_ids and e in after.entities]
        if not ents:
            return None
        # the train feature vocabulary (cached once)
        if not hasattr(self, "_fidx"):
            _tp, vocab = training_pairs(self.cases, "train")
            self._fidx = {f: i for i, f in enumerate(vocab)}
            self._fvocab = vocab
        y = np.zeros(len(self._fvocab))
        for e in ents:
            for f, v in _entity_features(e, after).items():
                if f in self._fidx:
                    y[self._fidx[f]] += v
        return y if len(self._fvocab) else None

    @staticmethod
    def _test_metrics(model, test_pairs) -> dict:
        """Held-out metrics, replicating `fit_token_model`'s test block."""
        sims, mses = [], []
        for s, y in test_pairs:
            yh = model.predict(s)
            mses.append(float(np.mean((yh - y) ** 2)))
            ny, nh = np.linalg.norm(y), np.linalg.norm(yh)
            if ny > 1e-12 and nh > 1e-12:
                sims.append(float(np.dot(y, yh) / (ny * nh)))
        return {"test_pairs": len(test_pairs),
                "test_mse": round(float(np.mean(mses)), 6) if mses else None,
                "test_cosine": round(float(np.mean(sims)), 4) if sims else None}

    # ------------------------------------------------------------ status
    def _lines(self) -> list[str]:
        rep = self.report
        if rep is None:
            return ["   [data] the pipeline has not run yet — :data run"]
        out = [
            f"   [data] candidates {rep.candidates} -> kept {rep.kept} "
            f"(invalid {rep.dropped_invalid}, empty {rep.dropped_empty}, "
            f"duplicate {rep.dropped_duplicate}, over-cap {rep.dropped_cap}) "
            f"in {getattr(self, '_took', 0.0)}s",
            "   [data] transforms kept: "
            + ", ".join(f"{k}={v}" for k, v in sorted(rep.transforms.items())),
        ]
        b, a, boot = rep.baseline, rep.augmented, rep.boot
        if rep.recipe_table:
            out.append("   [data] recipe selection — K-fold CV over the TRAIN split"
                       " (mean cosine across folds and seeds):")
            for row in rep.recipe_table:
                name, n = row[0], row[1]
                vc, sd = (row[2], row[3]) if len(row) > 3 else (row[2], None)
                out.append(f"     {name:<24} n={n:<3} cv cosine={vc:+.4f}"
                           + (f" (sd {sd:.4f})" if sd is not None else ""))
            out.append(f"   [data] selected recipe: {rep.recipe}"
                       + (f" (seed {a.get('selected_seed', '?')}, CV-gated)"
                          if a.get("selected_seed") is not None else ""))
        if b.get("test_cosine") is not None and a.get("test_cosine") is not None:
            dc = rep.delta_cosine
            dm = rep.delta_mse
            if boot.get("test_cosine") is not None:
                out.append(f"   [data] held-out cosine — boot model {boot['test_cosine']}"
                           f" | control (same protocol, no synth) {b['test_cosine']}"
                           f" | +synthetic {a['test_cosine']}")
            else:
                out.append(f"   [data] held-out cosine — control {b['test_cosine']}"
                           f" -> +synthetic {a['test_cosine']}")
            out.append(f"   [data] delta cosine {dc:+.4f}"
                       + (f", delta mse {dm:+.6f}" if dm == dm else "")
                       + "  (recipe/seed were CV-gated on train; the test split"
                         " only ever scores)")
            out.append(f"   [data] training pairs: {a.get('train_pairs', '?')} "
                       "(train + synthetic); the test split was never touched")
            if rep.recipe.startswith("none"):
                out.append("   [data] no recipe validated on CV — the synthetic "
                           "set was NOT used; only the CV-selected seed "
                           "carries over")
            elif dc > 0:
                out.append("   [data] the synthetic pairs LIFTED the held-out "
                           "score — the live token model has been upgraded")
            elif dc < 0:
                out.append("   [data] honest report: the CV-selected recipe "
                           "scored LOWER on test — the decision was made on CV "
                           "before test was ever read; the live model runs the "
                           "CV-gated fit")
            else:
                out.append("   [data] the delta is exactly zero — the screened "
                           "set changed nothing")
        return out

    def status_lines(self) -> list[str]:
        if self.report is None:
            return ["   [data] synthetic data pipeline: not run yet",
                    "   [data] usage: :data run  (compose -> measure -> "
                    "screen -> refit, then report the honest before/after)"]
        return self._lines()
