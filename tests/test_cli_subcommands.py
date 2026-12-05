"""`python -m nlcl <sub-command>` forwards to the existing tools (additive CLI test)."""
import io
import unittest
from contextlib import redirect_stdout, redirect_stderr

from nlcl import __main__ as cli


class SubcommandTests(unittest.TestCase):
    def test_table(self):
        for k in ("concept", "selftest", "auto", "autopilot", "bench"):
            self.assertIn(k, cli.SUBCOMMANDS)

    def test_auto_status(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["auto", "status"])
        self.assertEqual(rc, 0)
        self.assertIn("rules:", buf.getvalue())

    def test_selftest(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["selftest"])
        self.assertEqual(rc, 0)

    def test_help_lists_subcommands(self):
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit):
            cli.main(["--help"])
        self.assertIn("sub-commands", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
