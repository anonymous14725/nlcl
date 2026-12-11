"""The Parallel Tensor-Buffer Architecture (`nlcl.autonomy.v4`).

Covers the v4.0 blueprint:

* TBSM     tensor-buffer windows, OOV LOCALIZATION (which window is
           off-pattern), buffer-to-buffer transition energies, the fitted
           transition operator stays a contraction, trajectory residual
* HW       the hardware profiler: tier thresholds, per-tier tuning, pinned
           profiles, apply_profile patching the live ARL constants
* PRO      parallel thinking branches: all POS hypotheses evaluated at once,
           unsupported branches pruned with the honest reason, the winning
           branch committed through the shadow-stack gates; the low profile
           collapses to the sequential v3.1 behavior
* DSE      the domain synthesis engine: AST fact extraction, class-block
           recovery from fetched text, the full synthesize() run with its
           core-replay gate, persistence + boot replay

Everything runs OFFLINE against the baked seed code/cache: hermetic.
"""
import os
import tempfile
import unittest
from pathlib import Path

# hermetic: no network, no stray memory/ledger/synth files
_TMP = tempfile.mkdtemp(prefix="v4_test_")
os.environ["NLCL_GROWTH_OFFLINE"] = "1"
os.environ["NLCL_GROWTH_FILE"] = str(Path(_TMP) / "ledger.json")
os.environ["NLCL_META_FILE"] = str(Path(_TMP) / "meta_memory.json")
os.environ["NLCL_RESEARCH_FILE"] = str(Path(_TMP) / "research_log.jsonl")
os.environ["NLCL_SYNTH_DIR"] = str(Path(_TMP) / "synth")


def _stack():
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.core.token_tensor import fit_token_model
    import tempfile as _tf

    examples = load_corpus()
    kb = Knowledge(_tf.mkdtemp(prefix="v4_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    token, _v, metrics = fit_token_model(cases, rank=8, epochs=60)
    return examples, ev, models, token, metrics


class _GrowthState(unittest.TestCase):
    """Isolate the process-global growth state between tests."""

    def setUp(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        self._grown_before = list(lexicon.GROWN)
        self._kinds_before = {n: dict(m.kinds)
                              for n, m in modreg.load_modules().items()}
        self._iso = Path(tempfile.mkdtemp(prefix="v4_iso_"))
        self._env_before = {k: os.environ.get(k) for k in
                            ("NLCL_META_FILE", "NLCL_RESEARCH_FILE",
                             "NLCL_SYNTH_DIR", "NLCL_PROFILE")}
        os.environ["NLCL_META_FILE"] = str(self._iso / "meta.json")
        os.environ["NLCL_RESEARCH_FILE"] = str(self._iso / "log.jsonl")
        os.environ["NLCL_SYNTH_DIR"] = str(self._iso / "synth")
        os.environ.pop("NLCL_PROFILE", None)

    def tearDown(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        lexicon.GROWN[:] = self._grown_before
        for n, m in modreg.load_modules().items():
            saved = self._kinds_before.get(n, {})
            m.kinds.clear()
            m.kinds.update(saved)
        for k, v in self._env_before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        # a synthesized domain must not leak into other suites
        modreg._REGISTRY.pop("robotics", None)
        modreg._REGISTRY.pop("audio", None)


# ------------------------------------------------------------------ TBSM
class TestTensorBufferEngine(unittest.TestCase):
    KNOWN = {"create", "a", "game", "player", "called", "hero", "with",
             "health", "the", "of", "to", "set", "speed"}

    def _engine(self, **kw):
        from nlcl.autonomy.v4 import TensorBufferEngine
        return TensorBufferEngine(entity_slots=3, **kw)

    def test_overlapping_windows(self):
        from nlcl.autonomy.v4 import buffer_windows
        wins = buffer_windows(["a", "b", "c", "d", "e"], window=4, stride=1)
        self.assertEqual(wins, [["a", "b", "c", "d"], ["b", "c", "d", "e"]])
        self.assertEqual(buffer_windows(["x"], window=4), [["x"]])

    def test_oov_localization_to_the_exact_buffer(self):
        eng = self._engine()
        # 'scout' is a label ("called scout") — callers mark labels as known
        known = self.KNOWN | {"scout"}
        traj = eng.analyze("create a quadcopter called scout", known)
        self.assertEqual(traj.oov_words, ["quadcopter"])
        self.assertTrue(traj.anomaly_buffers)
        # the anomalous buffers are exactly those CONTAINING the word
        for i in traj.anomaly_buffers:
            self.assertIn("quadcopter", traj.buffers[i].tokens)
        # without the label marking, both unknowns surface (engine contract)
        traj2 = eng.analyze("create a quadcopter called scout", self.KNOWN)
        self.assertEqual(traj2.oov_words, ["quadcopter", "scout"])

    def test_in_grammar_sentence_has_no_anomaly(self):
        eng = self._engine()
        traj = eng.analyze("create a game player called hero with health 100",
                           self.KNOWN)
        self.assertEqual(traj.oov_words, [])
        self.assertEqual(traj.anomaly_buffers, [])   # numbers are known quantities

    def test_transition_operator_is_a_contraction_after_fit(self):
        import numpy as np
        eng = self._engine()
        eng.fit(["create a game player called hero with health 100",
                 "set speed of hero to 20",
                 "connect hero to store"], epochs=5)
        self.assertLessEqual(np.linalg.norm(eng.T, 2), 1.0 + 1e-9)
        # a fitted engine still localizes OOV
        traj = eng.analyze("create a quadcopter called scout", self.KNOWN | {"scout"})
        self.assertEqual(traj.oov_words, ["quadcopter"])

    def test_trajectory_residual_against_pattern_subspace(self):
        import numpy as np
        eng = self._engine()
        E = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
        res = eng.trajectory_residual(E, [0, 1])
        self.assertGreaterEqual(res, 0.0)
        self.assertLessEqual(res, 1.0)      # normalized by ||E||_F


# ------------------------------------------------------------------ HW
class TestHardwareProfiler(unittest.TestCase):
    def test_tier_thresholds(self):
        from nlcl.autonomy.v4.hardware import tier_for
        self.assertEqual(tier_for(2, 4.0, None, 0), "low")
        self.assertEqual(tier_for(4, 8.0, None, 0), "mid")
        self.assertEqual(tier_for(8, 16.0, None, 0), "high")
        self.assertEqual(tier_for(16, 64.0, "RTX 4090", 24.0), "max")

    def test_tuning_scales_with_tier(self):
        from nlcl.autonomy.v4.hardware import profile_tuning
        low = profile_tuning("low")
        high = profile_tuning("high")
        mx = profile_tuning("max")
        self.assertFalse(low["parallel_branches"])
        self.assertFalse(low["refit"])
        self.assertTrue(high["parallel_branches"])
        self.assertLess(low["max_workers"], high["max_workers"])
        self.assertLess(high["max_workers"], mx["max_workers"])
        self.assertLessEqual(low["token_rank"], high["token_rank"])
        # more cores lift the worker pool within a tier
        tuned = profile_tuning("mid", cpu_cores=12)
        self.assertGreater(tuned["max_workers"], profile_tuning("mid")["max_workers"])

    def test_pinned_profile_forces_the_tier(self):
        from nlcl.autonomy.v4.hardware import detect_hardware
        os.environ["NLCL_PROFILE"] = "max"
        try:
            hw = detect_hardware()
            self.assertEqual(hw.tier, "max")
            self.assertTrue(hw.forced)
            self.assertTrue(hw.tuning["parallel_branches"])
        finally:
            os.environ.pop("NLCL_PROFILE", None)

    def test_apply_profile_patches_the_live_retriever(self):
        import nlcl.autonomy.research.retriever as retr
        from nlcl.autonomy.v4.hardware import HardwareProfile, apply_profile
        before_workers = retr._MAX_WORKERS
        hw = HardwareProfile(tier="high", cpu_cores=16, ram_gb=64.0,
                             gpu_name="RTX 4090", gpu_vram_gb=24.0)
        t = apply_profile(hw, retr)
        try:
            self.assertEqual(retr._MAX_WORKERS, t["max_workers"])
            self.assertEqual(retr._WALL_BUDGET, t["wall_budget"])
            self.assertEqual(retr._DEEP_FETCH_PAGES, t["deep_fetch_pages"])
        finally:                     # never leak into other suites
            import nlcl.autonomy.research.retriever as r2
            r2._MAX_WORKERS = before_workers


# ------------------------------------------------------------------ PRO
class TestParallelReasoning(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics = _stack()

    def _growth_with_pro(self, tier="mid"):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.v4 import (DomainSynthesizer,
                                      ParallelReasoningOrchestrator,
                                      TensorBufferEngine)
        from nlcl.autonomy.v4.hardware import profile_tuning
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="v4_pro_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        tuning = profile_tuning(tier)
        tbsm = TensorBufferEngine(window=tuning["buffer_window"],
                                  entity_slots=tuning["entity_slots"])
        pro = ParallelReasoningOrchestrator(growth, tbsm, tuning)
        return ctrl, growth, pro

    def test_thinking_selects_the_supported_branch_and_prunes_the_rest(self):
        ctrl, growth, pro = self._growth_with_pro()
        report = pro.think("lidar", "create a lidar called eye")
        # the noun branch is the one the evidence supports
        self.assertEqual(report.selected, "noun")
        sel = [b for b in report.branches if b.selected]
        self.assertEqual(len(sel), 1)
        self.assertEqual(sel[0].hypothesis, "noun")
        # unsupported branches are pruned with the honest reason
        pruned = {b.hypothesis: b.pruned_because for b in report.branches
                  if not b.selected and b.pruned_because}
        self.assertTrue(any("no verb sense" in why for why in pruned.values()))
        self.assertTrue(any("no adjective sense" in why for why in pruned.values()))
        # and the winner committed through the shadow-stack gates
        self.assertTrue(report.grew)
        self.assertIn("lidar", growth.ledger.data["words"])
        self.assertIn("gates G1=True G2=True G3=True G4=True",
                      " ".join(report.lines))

    def test_low_profile_thinks_sequentially(self):
        ctrl, growth, pro = self._growth_with_pro(tier="low")
        self.assertFalse(pro.parallel)          # collapsed to the v3.1 path
        report = pro.think("lidar", "create a lidar called eye")
        self.assertTrue(report.grew)             # same commit, sequential think
        self.assertEqual(report.selected, "noun")

    def test_unanswerable_word_prunes_every_branch(self):
        ctrl, growth, pro = self._growth_with_pro()
        report = pro.think("zzzqqqxyzzy", "create a zzzqqqxyzzy called x")
        self.assertFalse(report.grew)
        self.assertEqual(report.selected, "")
        self.assertTrue(all(b.proposal is None for b in report.branches))


# ------------------------------------------------------------------ DSE
class TestDomainSynthesizer(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics = _stack()

    def _growth(self):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="v4_dse_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        return ctrl, growth

    def test_ast_fact_extraction(self):
        from nlcl.autonomy.v4.domain_synthesizer import parse_code_facts, SEED_CODE
        classes, attrs, methods = parse_code_facts(SEED_CODE["robotics"][0])
        self.assertIn("robotarm", classes)
        self.assertIn("position", attrs)
        self.assertIn("speed", attrs)
        self.assertIn("move", methods)
        self.assertNotIn("__init__", methods)    # dunder noise filtered

    def test_class_block_recovery_from_page_text(self):
        from nlcl.autonomy.v4.domain_synthesizer import extract_class_blocks
        page = ("Some intro text.\nclass Robot:\n    def __init__(self):\n"
                "        self.battery = 100\n    def move(self, d):\n"
                "        self.position += d\n\nunrelated prose\nclass Arm:\n"
                "    def grip(self, f):\n        pass\n")
        blocks = extract_class_blocks(page)
        self.assertEqual(len(blocks), 2)
        self.assertIn("class Robot:", blocks[0])
        self.assertIn("class Arm:", blocks[1])

    def test_synthesize_registers_a_working_domain(self):
        from nlcl import modules as modreg
        ctrl, growth = self._growth()
        from nlcl.autonomy.v4 import DomainSynthesizer
        dse = DomainSynthesizer(growth, {"max_workers": 2})
        result = dse.synthesize("robotics")
        self.assertTrue(result.registered, result.lines)
        # the module is in the live registry with seed-derived structure
        mod = modreg._REGISTRY.get("robotics")
        self.assertIsNotNone(mod)
        self.assertTrue(any("robot" in k or "arm" in k for k in mod.kinds))
        self.assertIn("move", mod.aliases or mod.keywords or ())
        # the domain's own probe sentence now parses through the session
        self.assertGreaterEqual(dse._interp_shapes(
            f"create a robotics {list(mod.kinds)[0] if len(mod.kinds) > 1 else 'object'} "
            f"called thing"), 1)
        # persistence: the blueprint was written and replays on boot
        synth_dir = Path(os.environ["NLCL_SYNTH_DIR"])
        self.assertTrue(any(synth_dir.glob("robotics.json")))
        from nlcl.autonomy.v4 import DomainSynthesizer as DS
        dse2 = DS(growth, {"max_workers": 2})
        modreg._REGISTRY.pop("robotics", None)     # wipe the live registration
        n = dse2.boot(growth)
        self.assertEqual(n, 1)                     # replayed + re-gated
        self.assertIn("robotics", modreg._REGISTRY)

    def test_invalid_name_is_refused(self):
        ctrl, growth = self._growth()
        from nlcl.autonomy.v4 import DomainSynthesizer
        dse = DomainSynthesizer(growth, {})
        result = dse.synthesize("NOT A NAME")
        self.assertFalse(result.registered)

    def test_no_stable_pattern_refuses_to_invent_one(self):
        from unittest import mock
        ctrl, growth = self._growth()
        from nlcl.autonomy.v4 import DomainSynthesizer
        from nlcl.autonomy.v4 import domain_synthesizer as ds_mod
        dse = DomainSynthesizer(growth, {})
        # a "domain" whose gathered code shares no pattern across files
        single = "class OnlyOne:\n    def __init__(self):\n        pass\n"
        with mock.patch.object(ds_mod, "SEED_CODE", {"flimsy": [single]}):
            result = dse.synthesize("flimsy")
            self.assertFalse(result.registered)
            self.assertTrue(any("no stable pattern" in ln for ln in result.lines))


if __name__ == "__main__":
    unittest.main()
