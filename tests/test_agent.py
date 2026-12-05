"""Tests for the autonomous agent layer (nlcl/agent.py).

The agent replaces the retired torch concept layer (whose benchmark section was
called "next_concept_graph") with a deterministic word/sentence graph, adds the
APL detection keys, a graph-driven sentence generator, beam search over
predicted paths, and a test-gated self-repair pipeline for the agent's own code.

Self-repair tests run against a SANDBOX COPY of the tree (agent.set_root), so
the live tree is never touched by a test.
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from nlcl import agent
from nlcl import minipl, solver
from nlcl.runtime import Session


class AplKeys(unittest.TestCase):
    def test_every_key_is_validated_against_the_array_kernel(self):
        keys = agent.load_apl_keys()
        self.assertGreaterEqual(len(keys), 15)
        self.assertIn("sum", keys)
        self.assertIn("average", keys)
        for w, notation in keys.items():
            sub = __import__("re").sub(r"\bv\b", "3 5 8", notation)
            sub = __import__("re").sub(r"\bn\b", "5", sub)
            self.assertIsNotNone(minipl.evaluate(sub), f"{w} -> {notation} does not evaluate")

    def test_a_command_word_is_never_an_apl_key(self):
        # 'mean' is a DEFINE grammar word - the key set must refuse to hijack it
        self.assertIn("mean", __import__("re").findall(r"mean", "mean"))
        self.assertNotIn("mean", agent.load_apl_keys())
        self.assertTrue(all(w not in agent._command_words() for w in agent.load_apl_keys()))

    def test_keys_reach_the_solver(self):
        self.assertIn("average", solver.TAUGHT)          # persistent baseline, not session-only
        self.assertIn("sum", solver.TAUGHT)

    def test_solve_questions_answer_through_the_keys(self):
        s = Session("t", backend="off")
        s.interactive = False
        s.auto_yes = True
        out = "\n".join(s.handle("what is the maximum of 3 7 2"))
        self.assertIn("⌈/3 7 2", out)
        self.assertIn("7", out)


class Recognizer(unittest.TestCase):
    """The graph recognizer: same pinned cases the retired concept layer shipped, no torch."""

    def test_the_pinned_cases_hold(self):
        g = agent.graph()
        for src, ctx, want in agent.SELFTEST_CASES:
            r = g.canonicalize(src, ctx)
            self.assertEqual(r["canonical"], want, f"{src!r} -> {r}")
            self.assertEqual(r["decision"], "use", src)
            self.assertGreaterEqual(r["confidence"], agent.CONF_THRESHOLD, src)

    def test_out_of_domain_input_is_refused(self):
        r = agent.graph().canonicalize("create a script file called 'ping.bat' and ping of website 'www.google.com'")
        self.assertIn(r["decision"], ("ask", ""), r)
        self.assertNotEqual(r["decision"], "use")

    def test_a_name_it_has_never_seen_survives_as_a_copy_pointer(self):
        r = agent.graph().canonicalize("please deploy a game coin named zuvofa")
        self.assertEqual(r["canonical"], "create a game coin called zuvofa")

    def test_learned_variants_never_map_known_command_words(self):
        g = agent.graph()
        for poison in ("called->to", "create->add", "an->a"):
            src, dst = poison.split("->")
            self.assertNotEqual(g.variants.get(src), dst, poison)

    def test_the_session_falls_back_to_the_graph_only_when_rules_find_nothing(self):
        s = Session("t", backend="off")
        s.interactive = False
        s.auto_yes = True
        out = "\n".join(s.handle("please spawn 4 game monsters having health 30"))
        self.assertEqual(sum(1 for e in s.state.entities.values() if e.kind == "enemy"), 4)
        self.assertTrue(all(e.props.get("health") == 30 for e in s.state.entities.values()), out)


class Generator(unittest.TestCase):
    WORDS = [agent.Word("construct", "verb", "create"), agent.Word("eliminate", "verb", "delete"),
             agent.Word("retitle", "verb", "rename"), agent.Word("foe", "kind", "enemy"),
             agent.Word("hp", "prop", "health"), agent.Word("speedy", "adj", "fast")]

    def test_rows_are_labelled_complete_and_deterministic(self):
        g = agent.graph()
        a = g.generate(self.WORDS, 120, seed=5)
        b = g.generate(self.WORDS, 120, seed=5)
        self.assertEqual([r["text"] for r in a], [r["text"] for r in b])
        self.assertGreater(len(a), 60)
        for r in a:
            self.assertTrue(r["text"] and r["gold"])
            self.assertIn(r["word"], r["text"])

    def test_generated_solve_rows_reproduce_their_closed_form_answer(self):
        import re as _re
        g = agent.graph()
        rows = g.generate_solve(30, seed=3)
        self.assertGreaterEqual(len(rows), 20)
        for r in rows:
            sub = _re.sub(r"\bv\b", "3 5 8", r["notation"])
            sub = _re.sub(r"\bn\b", "5", sub)
            self.assertIsNotNone(minipl.evaluate(sub), r)

    def test_graph_stats_replace_the_neural_next_concept_metrics(self):
        st = agent.graph().next_concept_stats()
        self.assertIn("tokens", st)
        self.assertIn("perplexity", st)
        self.assertGreater(st["tokens"], 1000)                 # learned from the train split, deterministically
        self.assertGreater(st["perplexity"], 1.0)


class BeamSearch(unittest.TestCase):
    def test_the_best_passing_path_wins(self):
        cands = [agent.Action("rule", (["a"], ["x"]), "a"), agent.Action("rule", (["b"], ["y"]), "b"),
                 agent.Action("rule", (["c"], ["z"]), "c")]

        def predict(path):
            good = {"a", "b"}
            return len([x for x in path if x.note in good]) / 3

        def passes(sub):
            return all(x.note in ("a", "b") for x in sub)

        best, explored = agent.beam_search(cands, predict, passes, k=2, max_depth=3)
        self.assertEqual({x.note for x in best}, {"a", "b"})
        self.assertTrue(explored)

    def test_nothing_passing_yields_no_actions(self):
        best, _ = agent.beam_search([agent.Action("rule", (["a"], ["x"]), "a")],
                                    lambda p: 1.0, lambda s: False, k=2)
        self.assertEqual(best, [])


class AgentCycle(unittest.TestCase):
    def test_the_cycle_commits_what_passes_the_gates(self):
        import tempfile as tf
        d = Path(tf.mkdtemp(prefix="nlagent_"))
        old = os.environ.get("NLCL_AUTO_DIR")
        os.environ["NLCL_AUTO_DIR"] = str(d)
        out = []
        try:
            words = [agent.Word("conjure", "verb", "create"), agent.Word("stamina", "prop", "health")]
            from nlcl import autopilot as ap
            before = {(" ".join(a), " ".join(b)) for a, b in ap.read_tsv(d / "rules.tsv")} \
                if (d / "rules.tsv").exists() else set()
            rec = agent.cycle(6, force=True, words=words, check_modules=False, log=out.append,
                              repair=False, plan_override=dict(dev_sentences=120, train_sentences=240))
            self.assertTrue(rec["ran"], out)
            self.assertIn("graphs:", "\n".join(out))
            self.assertIn("generated", json.dumps(rec))
            rules = {(" ".join(a), " ".join(b)) for a, b in ap.read_tsv(d / "rules.tsv")}
            self.assertIn(("conjure", "create"), rules)
            self.assertIn(("stamina", "health"), rules)
            self.assertGreater(len(rules), len(before))
            self.assertTrue((d / "history.jsonl").exists())
            hist = json.loads((d / "history.jsonl").read_text().splitlines()[-1])
            self.assertTrue(hist["agent"])
            self.assertIn("next_concept", hist["graphs"])
        finally:
            if old is None:
                os.environ.pop("NLCL_AUTO_DIR", None)
            else:
                os.environ["NLCL_AUTO_DIR"] = old
            shutil.rmtree(d, ignore_errors=True)
            from nlcl import lexicon
            from nlcl import autopilot as ap
            lexicon.USER.pop(ap.AUTO, None)
            lexicon.QUARANTINE.clear()
            ap.PARAMS.clear()
            ap._CANON_OK.clear()
            ap._EV = None


class SelfRepair(unittest.TestCase):
    """The code plane: a defect is repaired only through the test gate, in a sandbox."""

    SANDBOX = None

    @classmethod
    def setUpClass(cls):
        cls.SANDBOX = Path(tempfile.mkdtemp(prefix="nlcl_sb_"))
        shutil.copytree(Path(agent.__file__).resolve().parent.parent, cls.SANDBOX,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "node_modules", ".nlcl_backup",
                                                      ".venv", "venv", "build_out", ".pio", "nlcl_auto",
                                                      "screenshots", "build", ".pytest_cache"),
                        dirs_exist_ok=True)
        agent.set_root(cls.SANDBOX)
        os.environ["NLCL_AUTO_DIR"] = str(cls.SANDBOX / "nlcl_auto")

    @classmethod
    def tearDownClass(cls):
        agent.set_root(None)
        os.environ.pop("NLCL_AUTO_DIR", None)
        shutil.rmtree(cls.SANDBOX, ignore_errors=True)

    def test_green_tests_mean_nothing_is_repaired(self):
        rec = agent.self_repair(tests=["tests.test_solve"], patches=[], root=self.SANDBOX, log=lambda m: None)
        self.assertFalse(rec["repaired"])
        self.assertEqual(rec["reason"], "tests green")

    def test_a_planted_defect_is_repaired_through_the_gate_and_can_be_rolled_back(self):
        target = self.SANDBOX / "nlcl" / "minipl.py"
        good = target.read_text(encoding="utf-8")
        planted = '    raise RuntimeError("planted by the test")\n'
        target.write_text(good.replace("    toks = lex(src)", planted + "    toks = lex(src)", 1), encoding="utf-8")
        try:
            res = agent.run_tests(["tests.test_solve"], root=self.SANDBOX)
            self.assertFalse(res["ok"])                        # the defect really breaks the suite

            defect = planted
            rec = agent.self_repair(tests=["tests.test_solve"],
                                    patches=[[agent.Patch("nlcl/minipl.py", search=defect, replace="")]],
                                    root=self.SANDBOX, log=lambda m: None)
            self.assertTrue(rec["repaired"], rec)
            self.assertEqual(target.read_text(encoding="utf-8"), good)
            self.assertTrue((self.SANDBOX / "nlcl_auto" / "code_patches.jsonl").exists())
            # and the pipeline leaves the suite green
            self.assertTrue(agent.run_tests(["tests.test_solve"], root=self.SANDBOX)["ok"])
            # rollback restores the pre-patch (broken) content - undo is always available
            msg = agent.rollback_code(root=self.SANDBOX)
            self.assertIn("restored", msg)
            self.assertIn(planted, target.read_text(encoding="utf-8"))
        finally:
            target.write_text(good, encoding="utf-8")

    def test_a_patch_that_does_not_pass_the_gate_is_discarded(self):
        target = self.SANDBOX / "nlcl" / "minipl.py"
        good = target.read_text(encoding="utf-8")
        planted = '    raise RuntimeError("planted by the test")\n'
        target.write_text(good.replace("    toks = lex(src)", planted + "    toks = lex(src)", 1), encoding="utf-8")
        try:
            # the offered "fix" is itself broken: it must be rejected, the tree left broken-but-untouched
            rec = agent.self_repair(tests=["tests.test_solve"],
                                    patches=[[agent.Patch("nlcl/minipl.py", search="not-in-the-file", replace="")]],
                                    root=self.SANDBOX, log=lambda m: None)
            self.assertFalse(rec["repaired"])
            self.assertIn(planted, target.read_text(encoding="utf-8"))      # nothing was changed
        finally:
            target.write_text(good, encoding="utf-8")

    def test_offline_without_a_candidate_nothing_is_changed(self):
        rec = agent.self_repair(tests=["tests.test_solve"], root=self.SANDBOX, patches=[], log=lambda m: None)
        # the sandbox is green: nothing to repair, nothing changed
        self.assertFalse(rec["repaired"])


class Cli(unittest.TestCase):
    def test_concept_subcommand_runs_the_graph_recognizer(self):
        from nlcl.__main__ import SUBCOMMANDS
        self.assertIn("concept", SUBCOMMANDS)
        self.assertIn("agent", SUBCOMMANDS)
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = SUBCOMMANDS["concept"][0](["--selftest"])
        self.assertEqual(rc, 0, buf.getvalue())

    def test_agent_selftest_cli(self):
        rc = agent.main(["selftest"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
