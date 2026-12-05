"""Autopilot: NLCL improves its own rules - sized to the machine, gated, reversible; code changes go through the agent's test-gated self-repair."""
import hashlib
import itertools
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from nlcl import autopilot as ap
from nlcl import lexicon
from nlcl.runtime import Session


def hw(**kw):
    base = dict(cpus=8, ram_total_mb=16000, ram_avail_mb=12000, load1=0.2, disk_free_gb=50.0, platform="linux")
    base.update(kw)
    return ap.Hardware(**base)


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="nlauto_")
        os.environ["NLCL_AUTO_DIR"] = self.dir
        self._reset()

    def tearDown(self):
        self._reset()
        os.environ.pop("NLCL_AUTO_DIR", None)
        shutil.rmtree(self.dir, ignore_errors=True)

    @staticmethod
    def _reset():
        lexicon.USER.pop(ap.AUTO, None)
        lexicon.QUARANTINE.clear()
        ap.PARAMS.clear()
        ap._CANON_OK.clear()
        ap._EV = None


class Plan(Base):
    def test_workers_follow_cpu_and_memory(self):
        self.assertEqual(ap.make_plan(hw(), 20, 100).workers, 7)                       # leaves one core free
        self.assertEqual(ap.make_plan(hw(cpus=1), 20, 100).workers, 1)
        self.assertEqual(ap.make_plan(hw(ram_avail_mb=1100), 20, 100).workers, 2)      # ~400 MB per worker
        self.assertEqual(ap.make_plan(hw(cpus=64, ram_avail_mb=200000), 20, 100).workers, 16)

    def test_counts_follow_measured_speed_budget_and_workers(self):
        slow = ap.make_plan(hw(cpus=2), 10, 20)
        fast = ap.make_plan(hw(), 10, 200)
        longer = ap.make_plan(hw(), 40, 200)
        self.assertLess(slow.train_sentences, fast.train_sentences)
        self.assertLess(fast.train_sentences, longer.train_sentences)
        self.assertLessEqual(fast.dev_sentences * 1 + fast.train_sentences, fast.rate * fast.workers * fast.budget_s)

    def test_it_waits_when_the_machine_is_busy_or_short_of_resources(self):
        self.assertTrue(ap.make_plan(hw(), 20, 100).idle)
        for bad in (hw(load1=7.5), hw(ram_avail_mb=300), hw(disk_free_gb=0.2)):
            p = ap.make_plan(bad, 20, 100)
            self.assertFalse(p.idle, bad)
            self.assertTrue(p.reason)
        self.assertTrue(ap.make_plan(hw(load1=7.5), 20, 100, force=True).idle)

    def test_probe_reports_this_machine(self):
        h = ap.probe()
        self.assertGreaterEqual(h.cpus, 1)
        self.assertGreater(h.ram_total_mb, 0)
        self.assertGreater(h.disk_free_gb, 0)

    def test_a_busy_machine_runs_no_cycle(self):
        real = ap.probe
        ap.probe = lambda: hw(load1=9.0)
        try:
            rec = ap.run_cycle(1, force=False, words=[ap.Word("conjure", "verb", "create")], log=lambda m: None)
        finally:
            ap.probe = real
        self.assertFalse(rec["ran"])
        self.assertIn("busy", rec["reason"])
        self.assertFalse((Path(self.dir) / "history.jsonl").exists())


class WordsToSentences(Base):
    WORDS = [ap.Word("construct", "verb", "create"), ap.Word("eliminate", "verb", "delete"), ap.Word("retitle", "verb", "rename"),
             ap.Word("foes", "kind", "enemies"), ap.Word("foe", "kind", "enemy"), ap.Word("hp", "prop", "health"),
             ap.Word("speedy", "adj", "fast")]

    def test_every_word_gets_its_share_and_labels_are_complete(self):
        rows = list(ap.sentences(self.WORDS, 300, seed=2))
        self.assertGreater(len(rows), 100)
        per = {w: sum(1 for r in rows if r["word"] == w) for w in {r["word"] for r in rows}}
        self.assertEqual(set(per), {"construct", "eliminate", "retitle", "foe", "hp", "speedy"})   # 'foes' (plural) has no frame
        self.assertLessEqual(max(per.values()) - min(per.values()), 1)
        for r in rows:
            self.assertTrue(r["text"] and r["gold"])
            self.assertIn(r["word"], r["text"])

    def test_deterministic(self):
        a = [r["text"] for r in ap.sentences(self.WORDS, 80, seed=5)]
        b = [r["text"] for r in ap.sentences(self.WORDS, 80, seed=5)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, [r["text"] for r in ap.sentences(self.WORDS, 80, seed=6)])

    def test_streams_a_large_number_without_holding_it(self):
        gen = ap.sentences(self.WORDS, 1_000_000, seed=1)
        first = list(itertools.islice(gen, 30_000))
        self.assertEqual(len(first), 30_000)
        self.assertGreater(len({r["text"] for r in first}), 5_000)

    def test_coverage_names_the_words_that_need_a_human(self):
        cov = ap.coverage(self.WORDS)
        self.assertEqual(cov["words"], 7)
        self.assertEqual(cov["with_sentences"], 6)
        self.assertEqual(cov["without"], ["foes"])

    def test_words_file(self):
        (Path(self.dir) / "words.tsv").write_text("# new words\nconjure\tverb\tcreate\nbad line\nzap\tnoun\tx\nGoblin\tkind\tEnemy\n")
        w = ap.read_words(Path(self.dir) / "words.tsv")
        self.assertEqual([(x.word, x.cls, x.target) for x in w], [("conjure", "verb", "create"), ("goblin", "kind", "enemy")])


class LabelsAndBlame(Base):
    ROW = dict(text="construct a game enemy called zabo", context=[], gold=["create a game enemy called zabo"], split="test")

    def test_labels_are_read_with_the_clean_configuration(self):
        """A rule that changes what 'enemy' means must not also change the label (it did, and hid itself)."""
        bad = [(["enemy"], ["coin"])]
        clean = ap.score([self.ROW], 1, [], [], {})[0]
        broken = ap.score([self.ROW], 1, bad, [], {})[0]
        self.assertTrue(clean["right"])
        self.assertFalse(broken["right"], broken["summary"])

    def test_blame_finds_the_rule_that_breaks_a_sentence(self):
        bad = [(["enemy"], ["coin"])]
        ap.score([self.ROW], 1, bad, [], {})
        self.assertEqual(ap.blame(self.ROW, bad, [], {}, ready=True), [(["enemy"], ["coin"])])
        self.assertEqual(ap.blame(self.ROW, [], [], {}), [])

    def test_a_rule_that_is_not_the_cause_is_not_blamed(self):
        rules = [(["enemy"], ["coin"]), (["zzzz"], ["create"])]
        ap.score([self.ROW], 1, rules, [], {})
        culprits = ap.blame(self.ROW, rules, [], {}, ready=True)
        self.assertEqual(culprits, [(["enemy"], ["coin"])])

    def test_parallel_scoring_equals_single_process(self):
        rows = [dict(r, split="test") for r in ap.sentences(WordsToSentences.WORDS, 260, seed=4)]
        one = ap.score(rows, 1, [], [], {})
        two = ap.score(rows, 2, [], [], {})
        self.assertEqual([x["right"] for x in one], [x["right"] for x in two])


class Bisect(Base):
    def test_culprits_are_found_and_the_safe_rules_kept(self):
        rules = [(["a%d" % i], ["x"]) for i in range(8)]
        bad = {("a3",), ("a6",)}
        keep, culprits = ap.safe_subset(rules, lambda sub: not any(tuple(r[0]) in bad for r in sub), 1e18)
        self.assertEqual({tuple(r[0]) for r in culprits}, bad)
        self.assertEqual(len(keep), 6)

    def test_all_good_is_one_check(self):
        calls = []
        keep, culprits = ap.safe_subset([(["a"], ["x"]), (["b"], ["y"])], lambda s: calls.append(1) or True, 1e18)
        self.assertEqual((len(keep), culprits, len(calls)), (2, [], 1))

    def test_interacting_halves_never_return_an_unverified_set(self):
        rules = [(["a"], ["x"]), (["b"], ["y"])]
        keep, _ = ap.safe_subset(rules, lambda s: len(s) < 2, 1e18)       # each alone passes, together they fail
        self.assertEqual(len(keep), 1)

    def test_deadline_stops_the_search(self):
        keep, culprits = ap.safe_subset([(["a%d" % i], ["x"]) for i in range(40)], lambda s: False, 0)
        self.assertEqual(keep, [])


class State(Base):
    def test_activate_from_disk_applies_rules_and_quarantine(self):
        d = Path(self.dir)
        ap.write_tsv(d / "rules.tsv", [(["conjure"], ["create"])], "t")
        ap.write_tsv(d / "quarantine.tsv", [(["creating"], ["create"])], "t")
        (d / "params.json").write_text('{"x": 1.5}')
        self.assertIn((["creating"], ["create"], 1), lexicon.rewrites())
        ap.activate_from_disk()
        rw = [(tuple(a), tuple(b)) for a, b, _ in lexicon.rewrites()]
        self.assertIn((("conjure",), ("create",)), rw)
        self.assertNotIn((("creating",), ("create",)), rw)                    # a built-in row can be switched off too
        self.assertEqual(ap.overlay({"x": 1.0, "y": 2.0}), {"x": 1.5, "y": 2.0})

    def test_writes_are_atomic_and_readable(self):
        f = Path(self.dir) / "r.tsv"
        ap.write_tsv(f, [(["a", "b"], ["c"]), (["d"], [])], "header", "meta")
        self.assertEqual(ap.read_tsv(f), [(["a", "b"], ["c"]), (["d"], [])])
        self.assertFalse(f.with_suffix(".tmp").exists())


class Schedule(Base):
    def test_commands_for_every_os_and_nothing_is_installed(self):
        c = ap.schedule_commands(12, 10)
        self.assertEqual(set(c), {"linux (cron)", "linux (systemd timer)", "macOS (launchd)", "windows (Task Scheduler)"})
        self.assertIn("0 */12 * * *", c["linux (cron)"])
        self.assertIn("StartInterval 43200", c["macOS (launchd)"])
        self.assertIn("schtasks /Create /SC HOURLY /MO 12", c["windows (Task Scheduler)"])
        self.assertIn("--minutes 10", c["linux (cron)"])

    def test_diagnose_report_points_at_the_gated_self_repair(self):
        path = Path(ap.diagnose(run_tests=False))
        self.assertTrue(path.exists())
        self.assertIn("test-gated pipeline", path.read_text())
        self.assertIn("rollback", path.read_text())


def source_hash() -> str:
    root = Path(ap.__file__).parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


class FullCycle(Base):
    NEW = [ap.Word("conjure", "verb", "create"), ap.Word("summon", "verb", "create"), ap.Word("vanquish", "verb", "delete"),
           ap.Word("christen", "verb", "rename"), ap.Word("goblin", "kind", "enemy"), ap.Word("stamina", "prop", "health")]

    def test_learns_new_words_switches_off_a_bad_rule_and_can_be_undone(self):
        d = Path(self.dir)
        ap.write_tsv(d / "rules.tsv", [(["enemy"], ["coin"])], "planted bad rule")
        before_src = source_hash()
        words = ap.inventory()[:30] + self.NEW
        out: list[str] = []
        rec = ap.run_cycle(8, force=True, words=words, check_modules=False, log=out.append,
                           plan_override=dict(dev_sentences=250, train_sentences=500))
        # self-debug
        self.assertEqual(rec["switched_off"], [["enemy", "coin"]])
        self.assertIn("enemy\tcoin", (d / "quarantine.tsv").read_text())
        self.assertNotIn("enemy\tcoin", (d / "rules.tsv").read_text())
        # learning from words with a known meaning
        rules = {(" ".join(a), " ".join(b)) for a, b in ap.read_tsv(d / "rules.tsv")}
        for pair in (("conjure", "create"), ("summon", "create"), ("vanquish", "delete"), ("christen", "rename"),
                     ("goblin", "enemy"), ("stamina", "health")):
            self.assertIn(pair, rules)
        # the gate: nothing got worse, words got better
        self.assertGreaterEqual(rec["final"]["core"]["accuracy"], rec["baseline"]["core"]["accuracy"] - 0.002)
        self.assertLessEqual(rec["final"]["core"]["silent_error_rate"], rec["baseline"]["core"]["silent_error_rate"] + 0.002)
        self.assertGreater(rec["final"]["dev"]["accuracy"], rec["baseline"]["dev"]["accuracy"] - 1e-9)
        self.assertGreaterEqual(rec["final"]["dev"]["accuracy"], 0.98)
        # it is in effect for a new session
        s = Session("t", backend="off")
        s.interactive = False
        s.auto_yes = True
        s.handle("conjure a game enemy called zed")
        self.assertEqual(s.state.resolve("zed").kind, "enemy")
        s.handle("christen zed to ned")
        self.assertIsNotNone(s.state.resolve("ned"))
        s.handle("vanquish ned")
        self.assertIsNone(s.state.resolve("ned"))
        # history + backup, and code is untouched
        self.assertTrue((d / "history.jsonl").exists())
        self.assertTrue(list((d / "backups").glob("0001")))
        self.assertEqual(source_hash(), before_src, "the autopilot must never edit Python source")
        # undo
        msg = ap.rollback()
        self.assertIn("restored", msg)
        self.assertIn("enemy\tcoin", (d / "rules.tsv").read_text())
        self.assertNotIn("conjure", (d / "rules.tsv").read_text())
        self.assertFalse((d / "quarantine.tsv").exists())

    def test_bench_words_measures_fidelity(self):
        r = ap.bench_words(200, log=lambda m: None)
        self.assertEqual(r["sentences"], 200)
        self.assertGreaterEqual(r["accuracy"], 0.97)
        self.assertLessEqual(r["silent_error_rate"], 0.02)
        self.assertGreater(r["per_second"], 5)


if __name__ == "__main__":
    unittest.main()
