"""python -m nlcl [script.nl] [options]"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .runtime import HELP, Session


def _run_concept(argv):
    # The retired torch concept layer is gone; the same CLI now runs the
    # deterministic graph recognizer (nlcl/agent.py) - no torch, fully offline.
    from .agent import recognize_main
    return recognize_main(argv)


def _run_selftest(argv):
    from .selftest import run as r
    return r()


def _run_auto(argv):
    from .autopilot import main as m
    return m(argv)


def _run_agent(argv):
    from .agent import main as m
    return m(argv)


def _run_bench(argv):
    from .bench.run import main as m
    return m(argv)


def _run_invariance(argv):
    # Three-level autonomy layer (nlcl.autonomy package): Level 1 gate,
    # Level 2 discovery, Level 3 self-modification, and its benchmark.
    # No args -> the full benchmark; otherwise the subcommand passes through:
    #   python -m nlcl invariance bench [--quick ...]
    #   python -m nlcl invariance autonomy [--all | --scenario NAME | --list]
    #   python -m nlcl invariance autonomy -i [--seed NAME]   (live loop)
    #   python -m nlcl invariance gate | discover | selftest
    from nlcl.autonomy.__main__ import main as m
    return m(["bench"] if not argv else list(argv))


# `python -m nlcl <name> ...` forwards to the same tool that `python -m nlcl.<module>` runs
SUBCOMMANDS = {
    "concept": (_run_concept, "graph recognizer: paraphrase -> canonical NLCL (deterministic, offline; --demo --selftest --json)"),
    "agent": (_run_agent, "autonomous agent: graph|recognize|cycle|hear|audit|selfrepair|rollback|selftest|demo|status"),
    "selftest": (_run_selftest, "domain-level self-test of the pre-registered grammar families"),
    "auto": (_run_auto, "autopilot: cycle|daemon|bench|status|rollback|diagnose|plan|schedule|agent|learn|audit|selfrepair"),
    "bench": (_run_bench, "reproducible benchmark (optionally: bench lockbox)"),
    "invariance": (_run_invariance, "three-level autonomy layer: bench (default) | autonomy [--all|--scenario NAME|--list | -i [--seed NAME] live loop] | gate | discover | selftest"),
}
SUBCOMMANDS["autopilot"] = SUBCOMMANDS["auto"]


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in SUBCOMMANDS and not Path(args[0]).is_file():
        for s in (sys.stdout, sys.stderr):
            try:
                s.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass
        return SUBCOMMANDS[args[0]][0](args[1:]) or 0
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(
        prog="nlcl", description="Natural Language Computational Language runtime",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="sub-commands (python -m nlcl <name> [options]):\n"
        + "\n".join(f"  {k:<9} {v[1]}" for k, v in SUBCOMMANDS.items() if k != "autopilot"))
    ap.add_argument("script", nargs="?", help="file with one natural-language instruction per line")
    ap.add_argument("-p", "--project", default="project", help="system/project name")
    ap.add_argument("-o", "--out", help="build directory (default ./build/<project>)")
    ap.add_argument("-b", "--backend", help="LLM backend: auto|off|ollama|groq|gemini|openrouter|cerebras|mistral|huggingface|github")
    ap.add_argument("-m", "--mode", default="hybrid", choices=["rules", "hybrid", "llm"])
    ap.add_argument("--vocab", default=str(Path.home() / ".nlcl" / "vocab.json"), help="adaptive vocabulary file")
    ap.add_argument("--trace", action="store_true", help="show tokens, composite tokens and IR for each line")
    ap.add_argument("--yes", action="store_true", help="auto-accept vocabulary proposals (now the default)")
    ap.add_argument("--confirm", action="store_true", help="ask again instead of the safe auto-approve default")
    ap.add_argument("--build", action="store_true", help="build after running the script")
    ap.add_argument("--run", action="store_true", help="build and run after the script")
    ap.add_argument("-c", "--command", action="append", help="instruction to execute (repeatable)")
    ap.add_argument("--autonomy", dest="autonomy", action="store_true", default=None,
                    help="run every state-changing op through the three-level invariance gate "
                         "(Level-2 discovery, Level-1 gate + cosine rule, Level-3 repair with its "
                         "intent cost; ':pattern'/':metrics' inside show the live pattern). "
                         "UNKNOWN words run the 4-ring AUTONOMOUS RESEARCH LOOP: plan -> "
                         "retrieve (L1-L4 web matrix) -> distill (E1-E4 evidence) -> "
                         "gate test on a shadow stack, retrying reflexively "
                         "('create a quadcopter called scout'; ':growth' lists what was "
                         "learned, ':meta' the learned source reliability). This is the "
                         "DEFAULT for the interactive session; scripts opt in with this flag.")
    ap.add_argument("--no-autonomy", dest="autonomy", action="store_false",
                    help="run the plain session without the three-level gate "
                         "(also the default for scripts and -c commands)")
    ap.add_argument("--sandbox", action="store_true",
                    help="autonomy sandbox: the research loop runs (web queries, evidence, "
                         "gate tests are logged) but commits to the live state are blocked "
                         "(same as ':sandbox on' inside the session)")
    ap.add_argument("--profile", choices=["low", "mid", "high", "max"], default=None,
                    help="v4.0 hardware profile override: auto-detect (default) or pin "
                         "low|mid|high|max — the stack self-tunes its parallelism, "
                         "research budget and refit depth to the machine (same as "
                         "NLCL_PROFILE=...; ':profile' inside the session)")
    a = ap.parse_args(args)
    if a.sandbox:
        os.environ["NLCL_SANDBOX"] = "1"
    if a.profile:
        os.environ["NLCL_PROFILE"] = a.profile

    s = Session(a.project, backend=a.backend, mode=a.mode, outdir=a.out, vocab_path=a.vocab,
                trace=a.trace, auto_yes=a.yes or not a.confirm)

    def emit(lines):
        for ln in lines:
            print(ln, flush=True)

    lines = []
    if a.script:
        lines = Path(a.script).read_text(encoding="utf-8-sig").splitlines()
    if a.command:
        lines += a.command

    # The live architecture is the DEFAULT experience of `python -m nlcl`: the
    # interactive session boots the three-level gate.  Scripts and -c commands
    # stay lightweight unless they opt in with --autonomy.
    use_gate = a.autonomy if a.autonomy is not None else not lines
    gate = None
    if use_gate:
        from nlcl.autonomy.integration import AutonomyGate
        gate = AutonomyGate.attach(s, out=print)
        print("== autonomy LIVE: the three-level gate is ACTIVE (every state op is "
              "discovered, gated and repairable; unknown words run the v4.1 "
              "parallel research loop and grow through the same gate)")
        if a.sandbox:
            print("== SANDBOX: research runs and gates are tested, but nothing is "
                  "committed to the live state")
        print("   inspect: :pattern  :metrics  :history  :growth  :lookup <word>  "
              " :research on|off  :forget <word>")
        print("   ARL:    :meta  :sources  :sandbox on|off  :audit <word>")
        print("   v4.1:   :hw (device profile)  :profile low|mid|high|max  "
              ":buffer <sentence> (tensor buffers)  :think <word> "
              "(parallel branches)  :synthesize <domain> [...] (new domains, "
              "several at once)")
        print("   v4.1:   :data run (synthetic data pipeline: compose -> "
              "measure -> screen -> CV-select -> refit)  :thinklive <word> "
              "(live thinking in this terminal)  :thinkweb [port] (live "
              "thinking in your browser, offline SSE)")

    if lines:
        for ln in lines:
            if ln.strip() and not ln.strip().startswith("#"):
                print(f"> {ln.strip()}")
            try:
                emit(gate.handle(ln) if gate else s.handle(ln))
            except EOFError:
                return 0
        if s.pending:
            print(f"(unanswered question: {s.pending.text})")
        if a.run:
            emit(s.run())
        elif a.build and s.dirty:           # a script ending in "build it" is not built twice
            emit(s.build())
        return 0

    if gate:
        print(f"NLCL {__version__} — live three-level autonomy. ':help' for help, ':quit' to exit.")
        print(f"backend: {s.backend or 'offline rules'}   domains: {', '.join(s.modules)}")
    else:
        print(f"NLCL {__version__} - natural language computational language. ':help' for help, ':quit' to exit.")
        print(f"backend: {s.backend or 'offline rules'}   domains: {', '.join(s.modules)}")
    while True:
        try:
            prompt = "? " if s.pending or s.llm_question else "> "
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        cmd, _, rest = line.strip().partition(" ")
        if cmd in (":concept", ":agent", ":selftest", ":bench"):
            import io
            from contextlib import redirect_stdout
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    fn = SUBCOMMANDS["agent" if cmd == ":agent" else cmd[1:]][0]
                    fn(rest.split() if cmd != ":concept" or rest.startswith("-") else [rest])
            except SystemExit:
                pass
            except Exception as e:
                print(f"! {cmd[1:]}: {type(e).__name__}: {e}")
            print(buf.getvalue(), end="")
            continue
        try:
            emit(gate.handle(line) if gate else s.handle(line))
        except EOFError:
            return 0
        except Exception as e:  # never crash the REPL
            print(f"! internal error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    sys.exit(main())
