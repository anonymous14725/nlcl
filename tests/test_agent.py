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


class CycleDiagnostics(unittest.TestCase):
    """The cycle must explain its own zeros: 0 candidates, 0 paths, a broken test runner."""

    def test_solve_verification_reproduces_iota_too(self):
        rows = agent.graph().generate_solve(12)
        self.assertEqual(len(rows), 12)
        # iota's notation holds the n placeholder (count of indices); the verifier
        # must substitute both v and n, or it wrongly reports 11/12
        self.assertEqual(agent.verify_solve(rows), len(rows))

    def test_beam_search_says_why_nothing_was_explored(self):
        cap: list = []
        best, explored = agent.beam_search([], lambda p: 0.0, lambda s: True, log=cap.append)
        self.assertEqual(best, [])
        self.assertEqual(explored, [])
        self.assertIn("no candidate actions", " ".join(cap))

        cap = []
        import time
        agent.beam_search([agent.Action("rule", (["a"], ["x"]), "a")], lambda p: 1.0, lambda s: True,
                           deadline=time.time() - 5, log=cap.append)
        self.assertIn("time budget", " ".join(cap))

    def test_run_tests_discovers_the_suite_with_or_without_a_package_init(self):
        import tempfile as tf
        for with_init in (True, False):
            with tf.TemporaryDirectory(prefix="nlrt_") as td:
                root = Path(td)
                (root / "tests").mkdir()
                if with_init:
                    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
                (root / "tests" / "test_nothing.py").write_text(
                    "import unittest\n\n\nclass T(unittest.TestCase):\n"
                    "    def test_ok(self):\n        self.assertTrue(True)\n", encoding="utf-8")
                res = agent.run_tests(None, root=root)
                self.assertTrue(res["ok"], (with_init, res))

    def test_self_repair_reports_a_broken_runner_instead_of_zero_fails(self):
        import tempfile as tf
        with tf.TemporaryDirectory(prefix="nlbr_") as td:
            root = Path(td)          # an empty root: no tests/ at all
            cap: list = []
            rec = agent.self_repair(root=root, log=cap.append)
            # no tests/ at all: the run cannot even start - it must say so, not "0 failing test(s)"
            self.assertFalse(rec["repaired"])
            self.assertIn("test runner broken", rec["reason"])
            self.assertTrue(any("without printing any FAIL/ERROR" in m for m in cap), cap)


class DeveloperDialog(unittest.TestCase):
    """hear(): the agent listens to the developer, understands the statement,
    and writes the learning into its OWN domain files - validate-before-accept,
    test-gated, atomically, restorable."""

    SANDBOX = None

    @classmethod
    def setUpClass(cls):
        cls.SANDBOX = Path(tempfile.mkdtemp(prefix="nlcl_hear_"))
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

    def tearDown(self):
        from nlcl import autopilot as ap
        from nlcl import lexicon
        lexicon.USER.pop(ap.AUTO, None)
        lexicon.QUARANTINE.clear()
        ap.PARAMS.clear()
        ap._CANON_OK.clear()
        ap._EV = None

    def test_a_new_word_is_written_into_the_domain_and_rolls_back(self):
        out = []
        rec = agent.hear('learn word "zapp" means delete', tests=[], log=out.append)
        self.assertEqual(rec["learned"], 1, (rec, out))
        tsv = self.SANDBOX / "nlcl" / "kb" / "lexicon" / "verb.tsv"
        self.assertIn("zapp\tdelete", tsv.read_text(encoding="utf-8"))
        journal = self.SANDBOX / "nlcl_auto" / "kb_patches.jsonl"
        self.assertTrue(journal.exists())
        self.assertEqual(json.loads(journal.read_text().splitlines()[-1])["what"]["word"], "zapp")
        msg = agent.rollback_kb(root=self.SANDBOX)
        self.assertIn("restored", msg)
        self.assertNotIn("zapp\tdelete", tsv.read_text(encoding="utf-8"))

    def test_an_apl_key_is_written_and_validated(self):
        rec = agent.hear('learn apl key "sigma" is +/v', tests=[], log=lambda m: None)
        self.assertEqual(rec["learned"], 1, rec)
        self.assertIn("sigma\t+/v", (self.SANDBOX / "nlcl" / "kb" / "apl_keys.tsv").read_text(encoding="utf-8"))

    def test_a_sentence_it_already_understands_is_not_learned(self):
        r = agent.hear("please deploy a game coin named zuvofa", tests=[], log=lambda m: None)
        self.assertEqual(r["learned"], 0)
        self.assertEqual(r["understood"], "create a game coin called zuvofa")
        self.assertEqual(r["decision"], "use")

    def test_refusals_carry_reasons(self):
        r1 = agent.hear('learn word "foe" means enemy', tests=[], log=lambda m: None)
        self.assertEqual(r1["learned"], 0)
        self.assertIn("already knows", r1["refused"])
        r2 = agent.hear('learn word "five" means create', tests=[], log=lambda m: None)
        self.assertEqual(r2["learned"], 0)
        self.assertIn("command word", r2["refused"])
        r3 = agent.hear('learn word "zog" is a verb meaning fly', tests=[], log=lambda m: None)
        self.assertEqual(r3["learned"], 0)
        self.assertIn("must mean", r3["refused"])
        r4 = agent.hear('learn apl key "mean" is +/v', tests=[], log=lambda m: None)
        self.assertEqual(r4["learned"], 0)
        self.assertIn("command word", r4["refused"])
        r5 = agent.hear('learn apl key "sigma" is ??v', tests=[], log=lambda m: None)
        self.assertEqual(r5["learned"], 0)
        self.assertIn("does not evaluate", r5["refused"])
        r6 = agent.hear('learn apl key "sum" is ⌈/v', tests=[], log=lambda m: None)
        self.assertEqual(r6["learned"], 0)
        self.assertIn("already keyed", r6["refused"])

    def test_the_test_gate_rolls_back_a_fact_that_breaks_the_suite(self):
        planted = self.SANDBOX / "tests" / "test_planted.py"
        planted.write_text("import unittest\n\n\nclass Planted(unittest.TestCase):\n"
                           "    def test_always_fails(self):\n        self.fail('planted')\n", encoding="utf-8")
        try:
            tsv = self.SANDBOX / "nlcl" / "kb" / "lexicon" / "verb.tsv"
            before = tsv.read_text(encoding="utf-8")
            rec = agent.hear('learn word "zappg" means delete', tests=["tests.test_planted"],
                             log=lambda m: None)
            self.assertEqual(rec["learned"], 0, rec)
            self.assertEqual(rec["refused"], "test gate")
            self.assertEqual(tsv.read_text(encoding="utf-8"), before)          # rolled back atomically
        finally:
            planted.unlink(missing_ok=True)

    def test_a_fact_that_keeps_the_suite_green_is_committed(self):
        import subprocess
        import sys
        rec = agent.hear('learn word "zappq" means delete', tests=["tests.test_solve"], log=lambda m: None)
        self.assertEqual(rec["learned"], 1, rec)
        p = subprocess.run([sys.executable, "-c",
                            "from nlcl import agent; print('zappq' in agent.WordGraph.build().nodes)"],
                           cwd=str(self.SANDBOX), capture_output=True, text=True, timeout=180)
        self.assertIn("True", p.stdout, p.stderr)


class ReflectiveAudit(unittest.TestCase):
    """audit(): the agent inspects its own products and - through the gates -
    cures defects in its own code."""

    def test_the_word_graph_counts_corpus_edges(self):
        sg = agent.graph()
        self.assertGreater(sg.wordgraph.describe()["edges"], 100)
        self.assertTrue(sg.wordgraph.neighbours("game"))

    def test_the_generator_never_emits_known_names(self):
        from nlcl import autopilot as ap
        sg = agent.graph()
        rows = sg.generate(ap.inventory(), 8000, seed=1001)
        bad = [r for r in rows if agent._collision_names(r, sg)]
        self.assertEqual(len(bad), 0, [r["gold"] for r in bad[:3]])

    def test_solve_forensics_never_skip_silently(self):
        rows = agent.graph().generate_solve(12)
        self.assertEqual(len(rows), 12)
        rows[0] = dict(rows[0], value="999 999")           # corrupt the closed-form answer
        ok, fails = agent.verify_solve_detailed(rows)
        self.assertEqual(ok, len(rows) - 1)
        self.assertEqual(len(fails), 1)
        self.assertIn("mismatch", fails[0]["reason"])
        self.assertEqual(fails[0]["expected"], "999 999")

    def test_the_live_tree_audits_clean(self):
        out = []
        rec = agent.audit(log=out.append)
        self.assertGreater(rec["edges"], 100)
        self.assertEqual(rec["collisions"], 0, out)
        self.assertEqual(rec["solve_ok"], 12)

    def test_audit_cures_an_old_style_generator_through_the_gate(self):
        import inspect
        sb = Path(tempfile.mkdtemp(prefix="nlcl_audit_"))
        shutil.copytree(Path(agent.__file__).resolve().parent.parent, sb,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "node_modules", ".nlcl_backup",
                                                      ".venv", "venv", "build_out", ".pio", "nlcl_auto",
                                                      "screenshots", "build", ".pytest_cache"),
                        dirs_exist_ok=True)
        old_env = os.environ.get("NLCL_AUTO_DIR")
        os.environ["NLCL_AUTO_DIR"] = str(sb / "nlcl_auto")
        try:
            # plant the field-report defect: a generator with NO name taboo
            methods = (inspect.getsource(agent.SentenceGraph._fresh_name) + "\n"
                        + inspect.getsource(agent.SentenceGraph._name_taboo)).rstrip("\n")
            f = sb / "nlcl" / "agent.py"
            src = f.read_text(encoding="utf-8")
            self.assertIn(methods + "\n\n", src)
            src = src.replace(methods + "\n\n", "", 1)
            src = src.replace("name = self._fresh_name(rnd)",
                              'name = "".join(rnd.choice("bdfgklmnprstvz") + rnd.choice("aeiou") '
                              'for _ in range(rnd.choice((2, 3))))', 1)
            f.write_text(src, encoding="utf-8")

            out = []
            rec = agent.audit(root=sb, sample=8000, seed=1001, gate_tests=["tests.test_solve"], log=out.append)
            self.assertGreater(rec["collisions"], 0, out)                     # the defect is seen
            self.assertTrue(rec["code_patch"]["applied"], (rec, out))         # and cured through the gate
            self.assertEqual(rec["collisions_after_patch"], 0, rec)
            # the call SITE is cured (the bare string also appears inside the
            # patch template itself - only the newline-terminated line is a call)
            self.assertIn("name = self._fresh_name(rnd)\n", f.read_text(encoding="utf-8"))
            # the journal records WHY the agent touched its own source
            j = json.loads((sb / "nlcl_auto" / "code_patches.jsonl").read_text().splitlines()[-1])
            self.assertEqual(j["reason"], "audit: generator name collisions")
            # rollback_code restores the defective (pre-cure) source: undo is always available
            agent.rollback_code(root=sb)
            cured = f.read_text(encoding="utf-8")
            self.assertNotIn("name = self._fresh_name(rnd)\n", cured)
            self.assertIn('name = "".join(rnd.choice("bdfgklmnprstvz")', cured)
        finally:
            if old_env is None:
                os.environ.pop("NLCL_AUTO_DIR", None)
            else:
                os.environ["NLCL_AUTO_DIR"] = old_env
            shutil.rmtree(sb, ignore_errors=True)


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
