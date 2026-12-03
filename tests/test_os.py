"""OS module: English -> PowerShell / cmd / bash / zsh / POSIX sh, safely."""
import base64
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path

from nlcl import modules as modreg
from nlcl import oscmd, shell
from nlcl.ir import Op
from nlcl.runtime import Session

SAMPLES = {
    "whoami": {}, "hostname": {}, "os_version": {}, "uptime": {}, "date_time": {}, "env_get": {"var": "HOME"},
    "env_set": {"var": "FOO", "value": "bar baz"}, "path_show": {}, "disk_free": {"dir": "."}, "memory_usage": {},
    "cpu_info": {}, "list_processes": {}, "find_process": {"name": "chrome"}, "kill_process": {"name": "notepad"},
    "ping": {"host": "example.com"}, "dns_lookup": {"host": "example.com"}, "show_ip": {}, "listening_ports": {},
    "download": {"url": "https://example.com/a.zip", "dst": "a.zip"}, "service_status": {"service": "sshd"},
    "service_start": {"service": "sshd"}, "service_stop": {"service": "sshd"}, "service_restart": {"service": "sshd"},
    "make_executable": {"path": "run.sh"}, "extract": {"src": "a.tar.gz", "dst": "out"}, "unique_lines": {"path": "a.txt"},
    "word_count": {"path": "a.txt"},
}

SENTENCES = [
    ("who am i", "whoami", {}), ("what is the computer name", "hostname", {}),
    ("what os is this", "os_version", {}), ("show the uptime", "uptime", {}), ("what is the date", "date_time", {}),
    ("show the environment variable HOME", "env_get", {"var": "HOME"}),
    ("set environment variable MODE to fast", "env_set", {"var": "MODE", "value": "fast"}),
    ("show my path", "path_show", {}), ("how much free disk space is there", "disk_free", {"dir": "."}),
    ("show the memory usage", "memory_usage", {}), ("how many cores do i have", "cpu_info", {}),
    ("list all running processes", "list_processes", {}), ("find process chrome", "find_process", {"name": "chrome"}),
    ("is nginx running", "find_process", {"name": "nginx"}),
    ("kill process named notepad", "kill_process", {"name": "notepad"}),
    ("terminate process 4242", "kill_process", {"pid": "4242"}),
    ("ping example.com", "ping", {"host": "example.com"}), ("resolve example.org", "dns_lookup", {"host": "example.org"}),
    ("show my ip address", "show_ip", {}), ("list the listening ports", "listening_ports", {}),
    ("download https://example.com/a.zip", "download", {"url": "https://example.com/a.zip", "dst": "a.zip"}),
    ("restart service sshd", "service_restart", {"service": "sshd"}), ("stop the service nginx", "service_stop", {"service": "nginx"}),
    ("show the status of service sshd", "service_status", {"service": "sshd"}),
    ("make run.sh executable", "make_executable", {"path": "run.sh"}),
    ("extract a.zip to out", "extract", {"src": "a.zip", "dst": "out"}),
    ("show the unique lines of a.txt", "unique_lines", {"path": "a.txt"}),
    ("how many words are in a.txt", "word_count", {"path": "a.txt"}),
]
NOT_OS = ["create a game enemy called goblin", "kill the enemy", "delete hero", "start the engine", "stop everything",
          "make hero fast", "show the moon", "set the speed of hero to 5", "run the game"]


def parse(t):
    r = shell.ShellParser().parse(t)
    return (r[0].props["intent"], {k: v for k, v in r[0].props.items() if k != "intent"}) if r else None


def op_of(intent, **slots):
    return Op("SHELL", props={"intent": intent, **slots})


class Sentences(unittest.TestCase):
    def test_sentences_become_intents(self):
        for text, intent, slots in SENTENCES:
            self.assertEqual(parse(text), (intent, slots), text)

    def test_everyday_sentences_are_not_taken_for_terminal_commands(self):
        for text in NOT_OS:
            r = parse(text)
            self.assertTrue(r is None or r[0] not in oscmd.CATALOG, f"{text!r} -> {r}")


class Rendering(unittest.TestCase):
    def test_every_intent_has_all_five_targets(self):
        self.assertEqual(set(SAMPLES), set(oscmd.CATALOG))
        for intent, slots in SAMPLES.items():
            self.assertEqual(set(oscmd.CATALOG[intent].tpl), set(oscmd.TARGETS), intent)
            for t in oscmd.TARGETS:
                out = oscmd.render(op_of(intent, **slots), t)
                self.assertTrue(out.strip(), f"{intent}/{t}")
                self.assertIsNone(re.search(r"(?<![$@])\{[a-z_]+\}", out), f"{intent}/{t}: unfilled placeholder in {out!r}")

    def test_known_renderings(self):
        k = op_of("kill_process", name="notepad")
        self.assertEqual(oscmd.render(k, "powershell"), "Stop-Process -Name 'notepad' -Force")
        self.assertEqual(oscmd.render(k, "cmd"), 'taskkill /f /im "notepad.exe"')
        self.assertEqual(oscmd.render(k, "bash"), "pkill -- 'notepad'")
        self.assertEqual(oscmd.render(op_of("kill_process", pid="42"), "cmd"), "taskkill /f /pid 42")
        self.assertEqual(oscmd.render(op_of("ping", host="h.io"), "cmd"), "ping -n 4 \"h.io\"")
        self.assertEqual(oscmd.render(op_of("ping", host="h.io"), "zsh"), "ping -c 4 'h.io'")
        self.assertEqual(oscmd.render(op_of("disk_usage", dir="d"), "zsh").split()[0], "find")      # BSD: no du -b
        self.assertIn("sed -i ''", oscmd.render(op_of("replace_text", path="a", old="x", new="y"), "zsh"))
        self.assertTrue(oscmd.render(op_of("make_executable", path="a"), "powershell").startswith("#"))

    def test_cmd_fallback_to_powershell_is_lossless(self):
        op = op_of("word_count", path="a b.txt")
        cmd = oscmd.render(op, "cmd")
        self.assertTrue(cmd.startswith("powershell -NoProfile -EncodedCommand "))
        decoded = base64.b64decode(cmd.rsplit(" ", 1)[1]).decode("utf-16-le")
        self.assertEqual(decoded, oscmd.render(op, "powershell"))


class Injection(unittest.TestCase):
    def test_hostile_arguments_never_reach_a_shell(self):
        for text in ("ping example.com; rm -rf /", "ping $(reboot)", "kill process named a;b", "kill process named $(x)",
                     "restart service x; reboot", "download https://x.io/a`id`", "download https://x.io/a b"):
            r = parse(text)
            self.assertTrue(r is None or r[0] not in ("ping", "kill_process", "service_restart", "download")
                            or all(c not in str(r[1]) for c in ";$`"), f"{text!r} -> {r}")

    def test_cmd_refuses_what_it_cannot_quote(self):
        for bad in ('a"b', "a%PATH%", "a&b", "a|b", "a^b", "a<b", "a>b"):
            with self.assertRaises(oscmd.OsError):
                oscmd.render(op_of("extract", src=bad, dst="out"), "cmd")

    def test_values_are_quoted_not_executed(self):
        d = tempfile.mkdtemp()
        try:
            cmd = oscmd.render(op_of("env_set", var="V", value="$(touch pwned); `touch pwned2`"), "bash")
            subprocess.run(["bash", "-c", cmd + "; echo ok"], cwd=d, capture_output=True, timeout=20)
            self.assertEqual(os.listdir(d), [])
        finally:
            shutil.rmtree(d, ignore_errors=True)


class NeverRunsDangerousThings(unittest.TestCase):
    def test_kill_is_preview_only(self):
        p = subprocess.Popen(["sleep", "30"])
        try:
            sp = shell.ShellParser()
            op = sp.parse(f"kill process with pid {p.pid}")[0]
            out = shell.execute(op, Path("."))
            self.assertTrue(out.startswith("preview only"))
            self.assertIn(f"kill {p.pid}", out)
            time.sleep(0.2)
            self.assertIsNone(p.poll(), "NLCL must not kill the process itself")
        finally:
            p.kill()
            p.wait()

    def test_service_and_download_are_preview_only(self):
        for text in ("restart service sshd", "download https://example.com/a.zip", "ping example.com"):
            op = shell.ShellParser().parse(text)[0]
            self.assertTrue(shell.execute(op, Path(".")).startswith("preview only"), text)

    def test_destructive_intents_need_confirmation(self):
        s = Session("t", backend="off")
        s.interactive = False
        for intent in ("kill_process", "service_start", "service_stop", "service_restart", "delete"):
            self.assertTrue(s.kb.needs_confirmation(intent), intent)
        for intent in ("whoami", "ping", "list_processes", "word_count"):
            self.assertFalse(s.kb.needs_confirmation(intent), intent)


class CrossCheck(unittest.TestCase):
    """bash and POSIX sh (dash) really run the rendering; it must equal the Python reference."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="nlcl_os_"))
        (self.root / "a.txt").write_text("b\na\nb\nc d e\n", encoding="utf-8")
        (self.root / "docs").mkdir()
        (self.root / "docs" / "x.txt").write_text("hello\n", encoding="utf-8")
        with tarfile.open(self.root / "a.tar.gz", "w:gz") as t:
            t.add(self.root / "a.txt", arcname="inside.txt")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def check(self, intent, shells=("bash", "sh"), **slots):
        for sh in shells:
            if not shell.shell_available(sh):
                continue
            ok, why = shell.crosscheck(op_of(intent, **slots), self.root, sh)
            self.assertTrue(ok, f"{intent} on {sh}: {why}")

    def test_read_only_os_intents(self):
        self.check("whoami")
        self.check("hostname")
        self.check("env_get", var="HOME")
        self.check("path_show")
        self.check("os_version")
        self.check("word_count", path="a.txt")
        self.check("unique_lines", path="a.txt")

    def test_extract(self):
        self.check("extract", src="a.tar.gz", dst="out")

    def test_file_intents_under_posix_sh(self):
        self.check("list_files", shells=("sh",), patterns=["*.txt"], kind="file", dir=".", recursive=False)
        self.check("count_files", shells=("sh",), patterns=["*"], kind="file", dir=".", recursive=True)
        self.check("make_dir", shells=("sh",), path="n/m")
        self.check("copy", shells=("sh",), kind="any", src="a.txt", dst="b.txt")
        self.check("delete", shells=("sh",), path="docs", kind="any", recursive=True)
        self.check("count_lines", shells=("sh",), path="a.txt")
        self.check("sort_lines", shells=("sh",), path="a.txt")
        self.check("search_text", shells=("sh",), path="a.txt", text="b")


class Scripts(unittest.TestCase):
    STEPS = "make a folder called out then copy a.txt to out then count the lines in a.txt then list the files in out"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nlcl_scr_"))
        (self.tmp / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        (self.tmp / "old.txt").write_text("x\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, steps):
        s = Session("t", backend="off")
        s.interactive = False
        s.auto_yes = True
        out = "\n".join(s.handle(f'create an os script called nightly with steps "{steps}"'))
        self.assertIn("created os script 'nightly'", out)
        s.handle(":build")
        return {p.name: p for p in Path(s.build_dir).rglob("scripts/*")}

    def test_five_scripts_and_a_readme(self):
        files = self.build(self.STEPS)
        self.assertEqual(set(files), {"nightly.ps1", "nightly.cmd", "nightly.sh", "nightly.zsh", "nightly.posix.sh", "README.md"})
        self.assertIn(b"\r\n", files["nightly.cmd"].read_bytes())
        self.assertNotIn(b"\r\n", files["nightly.sh"].read_bytes())

    def test_bash_and_sh_scripts_really_run(self):
        files = self.build(self.STEPS)
        for name, exe in (("nightly.sh", "bash"), ("nightly.posix.sh", "sh")):
            work = self.tmp / name
            shutil.copytree(self.tmp, work, ignore=shutil.ignore_patterns("nightly*"))
            r = subprocess.run([exe, str(files[name])], cwd=work, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((work / "out" / "a.txt").exists(), name)
            self.assertIn("2", r.stdout)
            self.assertIn("== 1/4 make a folder called out", r.stdout)
            self.assertEqual(subprocess.run([exe, "-n", str(files[name])]).returncode, 0)

    def test_every_script_passes_the_syntax_check_of_the_shells_available_here(self):
        files = self.build(self.STEPS + " then delete the file old.txt then kill process named zzz")
        for name, exe in (("nightly.sh", "bash"), ("nightly.posix.sh", "dash"), ("nightly.zsh", "zsh")):
            if shutil.which(exe):
                self.assertEqual(subprocess.run([exe, "-n", str(files[name])], capture_output=True).returncode, 0, name)

    def test_destructive_step_asks_first(self):
        files = self.build("delete the file old.txt")
        sh = str(files["nightly.sh"])
        r = subprocess.run(["bash", sh], cwd=self.tmp, input="n\n", capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 1)
        self.assertTrue((self.tmp / "old.txt").exists(), "declined: nothing may be deleted")
        r = subprocess.run(["bash", sh], cwd=self.tmp, input="y\n", capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.tmp / "old.txt").exists())

    def test_assume_yes_skips_the_question(self):
        files = self.build("delete the file old.txt")
        r = subprocess.run(["bash", str(files["nightly.sh"])], cwd=self.tmp, capture_output=True, text=True, timeout=60,
                           env={**os.environ, "ASSUME_YES": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.tmp / "old.txt").exists())

    def test_a_step_that_is_not_understood_stops_the_script(self):
        files = self.build("make a folder called one then show the moon then make a folder called two")
        r = subprocess.run(["bash", str(files["nightly.sh"])], cwd=self.tmp, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("NOT UNDERSTOOD", r.stderr)
        self.assertTrue((self.tmp / "one").exists())
        self.assertFalse((self.tmp / "two").exists(), "steps after an unknown step must not run")
        self.assertIn("NO - the script stops here", files["README.md"].read_text())

    def test_targets_can_be_limited(self):
        s = Session("t", backend="off")
        s.interactive = False
        s.handle('create an os script called w with steps "make a folder called x" with targets "windows"')
        s.handle(":build")
        names = {p.name for p in Path(s.build_dir).rglob("scripts/*") if p.name != "README.md"}
        self.assertEqual(names, {"w.ps1", "w.cmd"})


class Registry(unittest.TestCase):
    def test_module_is_registered(self):
        m = modreg.load_modules().get("os")
        self.assertIsNotNone(m)
        self.assertIn("script", m.kinds)


if __name__ == "__main__":
    unittest.main()
