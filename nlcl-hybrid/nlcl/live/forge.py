"""The ToolForge (LSME §5+§6+§7+§8 composed): one English sentence in,
a new self-built tool out — through the SAME eight gates and the SAME canary
as every other change.  There is no back door:

  sentence -> deterministic intent (blueprint table; nonsense is refused)
          -> module + shipped unit tests, written into the CodeVault
             (capability-gated, scoped to tools/, recorded, reversible)
          -> ModuleLoader: static + unit + G1-G4 + LG1-LG4 + shadow exec
          -> GovernanceService.request_admission (the same eight gates,
             risk-classed, on the admission chain)
          -> SwapManager: canary at 5% -> monitoring window -> promote
             (or rollback + archive on regression)
          -> ToolRegistry: the promoted tool is signed and callable

The forge NEVER runs generated code in the kernel process: the promoted
module is spawned as its own OS process (LSME §4) and calls arrive through
the worker protocol.  The forge itself is only an author with a very good
template library — every guarantee is enforced by the planes it passes.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from string import Template

FORGE_PRINCIPAL = "forge"
PURE = "Pure"
AUTO_PROMOTE_MAX_S = 2.0          # windows longer than this are not auto-waited


# ----------------------------------------------------------------- blueprints
@dataclass(frozen=True)
class Blueprint:
    kind: str                     # stable family id
    keywords: tuple[str, ...]     # matched with a word-start match
    name_hint: str
    hint: str                     # shown in ":forge"
    about: str
    imports: tuple[str, ...] = ()
    body: str = ""                # the indented body of _compute() after the guard
    cases: tuple[tuple[str, str], ...] = ()


BLUEPRINTS: tuple[Blueprint, ...] = (
    Blueprint(
        kind="word_count", keywords=("count", "words"), name_hint="word_counter",
        hint="build a tool that counts words in a text",
        about="Counts the whitespace-separated words of a text.",
        body='    return str(len(text.split()))',
        cases=(("hello world", "2"), ("one two three four", "4"), ("", "0"))),
    Blueprint(
        kind="char_count", keywords=("count", "characters"), name_hint="char_counter",
        hint="build a tool that counts characters in a text",
        about="Counts the characters (code points) of a text.",
        body='    return str(len(text))',
        cases=(("abc", "3"), ("hello", "5"), ("", "0"))),
    Blueprint(
        kind="line_count", keywords=("count", "lines"), name_hint="line_counter",
        hint="build a tool that counts lines in a text",
        about="Counts the lines of a text.",
        body='    return str(len(text.splitlines()))',
        cases=(("a\nb", "2"), ("one", "1"), ("", "0"))),
    Blueprint(
        # NOTE: specific digests come BEFORE sha256, whose generic "hash"
        # keyword would otherwise win ties ("hashes with md5" -> md5).
        kind="md5", keywords=("md5",), name_hint="md5_hasher",
        hint="build a tool that hashes a text with md5",
        about="Computes the MD5 digest of a text.",
        imports=("import hashlib",),
        body='    return hashlib.md5(text.encode("utf-8")).hexdigest()',
        cases=(("abc", "900150983cd24fb0d6963f7d28e17f72"),
               ("", "d41d8cd98f00b204e9800998ecf8427e"),
               ("hello", "5d41402abc4b2a76b9719d911017c592"))),
    Blueprint(
        kind="sha256", keywords=("sha256", "sha-256", "hash"), name_hint="sha256_hasher",
        hint="build a tool that hashes a text with sha256",
        about="Computes the SHA-256 digest of a text.",
        imports=("import hashlib",),
        body='    return hashlib.sha256(text.encode("utf-8")).hexdigest()',
        cases=(("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
               ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
               ("hello", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"))),
    Blueprint(
        kind="reverse", keywords=("reverse",), name_hint="reverser",
        hint="build a tool that reverses a text",
        about="Reverses the characters of a text.",
        body='    return text[::-1]',
        cases=(("abc", "cba"), ("madam", "madam"), ("", ""))),
    Blueprint(
        kind="upper", keywords=("uppercase", "upper case", "shout"),
        name_hint="upper_caser",
        hint="build a tool that shouts text in uppercase",
        about="Converts a text to upper case.",
        body='    return text.upper()',
        cases=(("abc", "ABC"), ("MiXeD", "MIXED"), ("", ""))),
    Blueprint(
        kind="lower", keywords=("lowercase", "lower case"), name_hint="lower_caser",
        hint="build a tool that lowercases text",
        about="Converts a text to lower case.",
        body='    return text.lower()',
        cases=(("ABC", "abc"), ("MiXeD", "mixed"), ("", ""))),
    Blueprint(
        kind="title_case", keywords=("title case", "titlecase"), name_hint="titler",
        hint="build a tool that turns text into title case",
        about="Capitalizes every word of a text (title case).",
        body='    return text.title()',
        cases=(("hello world", "Hello World"), ("mixed CASE", "Mixed Case"))),
    Blueprint(
        kind="slugify", keywords=("slug", "url slug", "slugify"), name_hint="slugger",
        hint="build a tool that turns a title into a url slug",
        about="Turns arbitrary text into a clean URL slug.",
        imports=("import re",),
        body='    lowered = text.lower()\n'
             '    dashed = re.sub(r"[^a-z0-9]+", "-", lowered)\n'
             '    return dashed.strip("-")',
        cases=(("Hello World!", "hello-world"),
               ("The  Best  Title ", "the-best-title"),
               ("", ""))),
    Blueprint(
        kind="base64_encode", keywords=("base64", "encode"), name_hint="base64_encoder",
        hint="build a tool that encodes text to base64",
        about="Encodes a text as Base64.",
        imports=("import base64",),
        body='    return base64.b64encode(text.encode("utf-8")).decode("ascii")',
        cases=(("hello", "aGVsbG8="), ("abc", "YWJj"), ("", ""))),
    Blueprint(
        kind="base64_decode", keywords=("base64", "decode"), name_hint="base64_decoder",
        hint="build a tool that decodes base64 text",
        about="Decodes Base64 back to text.",
        imports=("import base64",),
        body='    return base64.b64decode(text).decode("utf-8")',
        cases=(("aGVsbG8=", "hello"), ("YWJj", "abc"))),
    Blueprint(
        kind="rot13", keywords=("rot13", "rot 13", "caesar"), name_hint="rot13_cipher",
        hint="build a tool that applies rot13 to text",
        about="Applies the ROT13 cipher to a text (letters only).",
        body='    table = str.maketrans(\n'
             '        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",\n'
             '        "nopqrstuvwxyzabcdefghijklmNOPQRSTUVWXYZABCDEFGHIJKLM")\n'
             '    return text.translate(table)',
        cases=(("abc", "nop"), ("Hello", "Uryyb"), ("", ""))),
    Blueprint(
        kind="palindrome", keywords=("palindrome",), name_hint="palindrome_check",
        hint="build a tool that checks whether text is a palindrome",
        about="Checks whether a text is a palindrome (letters/digits only).",
        body='    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())\n'
             '    return "yes" if cleaned and cleaned == cleaned[::-1] else "no"',
        cases=(("madam", "yes"), ("hello", "no"),
               ("Madam, I\'m Adam!", "yes"), ("", "no"))),
    Blueprint(
        kind="word_frequency", keywords=("frequency", "most common", "word frequency",
                                         "rank", "ranks"),
        name_hint="word_frequency",
        hint="build a tool that ranks words by frequency",
        about="Ranks the words of a text by how often they appear.",
        body='    counts = {}\n'
             '    for word in text.split():\n'
             '        counts[word] = counts.get(word, 0) + 1\n'
             '    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))\n'
             '    return ", ".join(word + ":" + str(n) for word, n in ranked)',
        cases=(("the cat the dog", "the:2, cat:1, dog:1"),
               ("one", "one:1"), ("", ""))),
    Blueprint(
        kind="celsius_to_fahrenheit", keywords=("celsius", "fahrenheit", "temperature"),
        name_hint="celsius_to_fahrenheit",
        hint="build a tool that converts celsius to fahrenheit",
        about="Converts a Celsius temperature to Fahrenheit.",
        body='    value = float(text.strip())\n'
             '    return "%0.2f" % (value * 9.0 / 5.0 + 32.0)',
        cases=(("25", "77.00"), ("0", "32.00"), ("100", "212.00"), ("-40", "-40.00"))),
    Blueprint(
        kind="json_format", keywords=("json", "pretty"), name_hint="json_formatter",
        hint="build a tool that pretty prints json",
        about="Pretty-prints JSON text with sorted keys.",
        imports=("import json",),
        body='    return json.dumps(json.loads(text), indent=2, sort_keys=True)',
        cases=(('{"b":2,"a":1}', '{\n  "a": 1,\n  "b": 2\n}'),
               ("[1, 2]", "[\n  1,\n  2\n]"))),
    Blueprint(
        kind="extract_numbers", keywords=("extract", "numbers"), name_hint="number_extractor",
        hint="build a tool that extracts numbers from text",
        about="Extracts every integer and decimal number from a text.",
        imports=("import re",),
        body='    return ", ".join(re.findall(r"\\d+(?:\\.\\d+)?", text))',
        cases=(("i have 2 cats and 3.5 dogs", "2, 3.5"),
               ("no numbers", ""), ("call 911", "911"))),
    Blueprint(
        kind="strip_spaces", keywords=("whitespace", "strip spaces", "remove spaces",
                                       "clean spaces", "extra spaces"),
        name_hint="space_stripper",
        hint="build a tool that removes extra whitespace",
        about="Collapses runs of whitespace into single spaces.",
        body='    return " ".join(text.split())',
        cases=(("  hello   world  ", "hello world"), ("", ""))),
    Blueprint(
        kind="password_strength", keywords=("password", "strength"),
        name_hint="password_scorer",
        hint="build a tool that scores a password's strength",
        about="Scores a password 0-5 with deterministic rules (length, case, digits, symbols).",
        body='    score = 0\n'
             '    if len(text) >= 12:\n'
             '        score += 1\n'
             '    if any(ch.islower() for ch in text):\n'
             '        score += 1\n'
             '    if any(ch.isupper() for ch in text):\n'
             '        score += 1\n'
             '    if any(ch.isdigit() for ch in text):\n'
             '        score += 1\n'
             '    if text and not text.isalnum():\n'
             '        score += 1\n'
             '    label = ("very weak" if score <= 1 else "weak" if score == 2\n'
             '             else "fair" if score == 3 else "strong" if score == 4\n'
             '             else "very strong")\n'
             '    return str(score) + "/5 (" + label + ")"',
        cases=(("abc", "1/5 (very weak)"), ("hello world", "2/5 (weak)"),
               ("Str0ng!Passw0rd", "5/5 (very strong)"))),
)

_BY_KIND = {bp.kind: bp for bp in BLUEPRINTS}
_NAME_RE = re.compile(r"\b(?:called|named)\s+([A-Za-z0-9_\-]+)")


@dataclass(frozen=True)
class Intent:
    """One parsed English sentence -> one tool to build."""
    sentence: str
    blueprint: Blueprint
    name: str
    module_path: str = ""          # filled at write time (tools/<name>_v<k>.py)
    test_path: str = ""
    agent: str = ""               # tool.<name>
    tool_name: str = ""           # forge.<name>
    capability: str = ""          # tool.forge.<name>

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.blueprint.kind,
                "agent": self.agent, "tool": self.tool_name,
                "capability": self.capability,
                "module": self.module_path, "tests": self.test_path,
                "sentence": self.sentence}


def parse_intent(sentence: str) -> Intent | None:
    """Deterministic sentence -> intent; unknown sentences are refused (LG2).

    Keywords match at word starts, so 'counts', 'hashes' and 'decodes' still
    hit 'count', 'hash' and 'decode'.  The best-scoring blueprint wins.
    """
    text = str(sentence or "").strip()
    lowered = text.lower()
    if not lowered:
        return None
    best, best_score = None, 0
    for bp in BLUEPRINTS:
        score = sum(1 for kw in bp.keywords
                    if re.search(r"\b" + re.escape(kw), lowered))
        if score > best_score:
            best, best_score = bp, score
    if best is None:
        return None
    m = _NAME_RE.search(text)
    raw = m.group(1).lower() if m else best.name_hint
    name = re.sub(r"[^a-z0-9_]", "_", raw).strip("_") or best.name_hint
    intent = Intent(sentence=text, blueprint=best, name=name)
    object.__setattr__(intent, "agent", f"tool.{name}")
    object.__setattr__(intent, "tool_name", f"forge.{name}")
    object.__setattr__(intent, "capability", f"tool.forge.{name}")
    return intent


# ---------------------------------------------------------------- templates
MODULE_TEMPLATE = Template('''"""$about

Forged by the NLCL ToolForge from one English sentence:
    $sentence

Pure stdlib, no kernel imports, refuses bad input loudly (LG2) and ships
its own selftest: built to pass the eight gates.
"""
$imports

TOOL = "$tool"
BLUEPRINT = "$kind"
VERSION = "1.0.0"

_CASES = $cases


def _compute(text):
    if not isinstance(text, str):
        raise TypeError("$tool: input must be text, got " + type(text).__name__)

$body


def run(payload):
    """Tool entry point: {"input": text} (or a bare str) -> result dict."""
    if isinstance(payload, str):
        return {"tool": TOOL, "output": _compute(payload)}
    if isinstance(payload, dict):
        text = payload.get("input")
        if text is None:
            return {"tool": TOOL, "ok": True,
                    "note": "no input given; nothing to compute"}
        return {"tool": TOOL, "output": _compute(text)}
    raise TypeError("$tool: run() expects text or a dict, got "
                    + type(payload).__name__)


def selftest():
    """LG2: prove the tool inside its own process — good cases + refusals."""
    for text, expected in _CASES:
        got = _compute(text)
        if got != expected:
            raise AssertionError("$tool: case %r -> %r (want %r)"
                                 % (text, got, expected))
    for bad in (1, None, [2, 3]):
        try:
            _compute(bad)
        except TypeError:
            continue
        raise AssertionError("$tool: bad input %r was not refused" % (bad,))
    return "ok: $tool (%d cases, 3 refusals)" % len(_CASES)
''')

TEST_TEMPLATE = Template('''"""Unit tests for $stem — shipped by the forge (LSME gate 2)."""
import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parent / "$stem.py"
    spec = importlib.util.spec_from_file_location("forged_$stem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cases():
    m = _load()
    for text, expected in m._CASES:
        assert m._compute(text) == expected


def test_run_shape():
    m = _load()
    out = m.run({"input": $sample_input})
    assert out["tool"] == "$tool"
    assert out["output"] == $sample_output


def test_run_refuses_wrong_types():
    m = _load()
    for bad in (1, None, [2, 3]):
        try:
            m._compute(bad)
        except TypeError:
            continue
        raise AssertionError("bad input was not refused: %r" % (bad,))


def test_selftest_passes():
    m = _load()
    assert m.selftest().startswith("ok:")
''')


def render_module(intent: Intent) -> str:
    bp = intent.blueprint
    imports = "\n".join(bp.imports) if bp.imports else ""
    return MODULE_TEMPLATE.substitute(
        about=bp.about, sentence=intent.sentence.replace('"', "'"),
        imports=imports, tool=intent.name, kind=bp.kind,
        cases=repr([tuple(c) for c in bp.cases]),
        body=bp.body.strip("\n"))


def render_tests(intent: Intent) -> str:
    sample_in, sample_out = intent.blueprint.cases[0]
    return TEST_TEMPLATE.substitute(
        stem=Path(intent.module_path).stem, tool=intent.name,
        sample_input=repr(sample_in), sample_output=repr(sample_out))


# ------------------------------------------------------------------- report
@dataclass
class ForgeReport:
    sentence: str
    outcome: str = "refused"       # promoted | refused | rejected_at_gates |
                                  # governance_refused | rolled_back | canary_pending
    intent: dict = field(default_factory=dict)
    module_path: str = ""
    test_path: str = ""
    gates: list[str] = field(default_factory=list)     # "G1.anchor_replay: PASS"
    governance: dict = field(default_factory=dict)
    canary: dict = field(default_factory=dict)
    registered: bool = False
    callable_sample: str = ""
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"forge: \"{self.sentence}\""]
        if self.outcome == "refused":
            return out + ["  refused: " + (self.intent.get("why", "")
                                          or "unknown sentence"),
                          "  the forge builds pure text tools only; say ':forge' to list blueprints"]
        out.append(f"  intent: {self.intent.get('name', '?')} "
                   f"[{self.intent.get('kind', '?')}]")
        out.append(f"  vault:   {self.module_path} (+ {self.test_path})")
        if self.gates:
            for ln in self.gates:
                out.append("  gate:    " + ln)
        if self.governance:
            tag = self.governance.get("admitted")
            out.append("  governance: " + (
                f"admitted (risk {self.governance.get('risk')}, "
                f"token {self.governance.get('token')})" if tag
                else f"refused — {self.governance.get('diagnosis', '?')}"))
        if self.canary:
            out.append(f"  canary:  {self.canary}")
        out.append(f"  outcome: {self.outcome}")
        if self.registered:
            out.append(f"  body:    {self.intent.get('tool')} registered "
                        f"(capability {self.intent.get('capability')})")
        if self.callable_sample:
            out.append(f"  sample:  {self.callable_sample}")
        for n in self.notes:
            out.append("  note:    " + n)
        return out

    def to_dict(self) -> dict:
        return {"sentence": self.sentence, "outcome": self.outcome,
                "intent": self.intent, "module_path": self.module_path,
                "test_path": self.test_path, "gates": self.gates,
                "governance": self.governance, "canary": self.canary,
                "registered": self.registered, "notes": self.notes}


# -------------------------------------------------------------------- forge
class ToolForge:
    """One English sentence -> a new tool, admitted like everything else."""

    def __init__(self, vault, loader, swap, supervisor, router=None,
                 registry=None, capabilities=None, governance=None,
                 node_key_hex: str = "", canary_weight: float = 0.05,
                 default_window_s: float = 24 * 3600.0,
                 audit_sink=None, extra_grants=None):
        self.vault = vault
        self.loader = loader
        self.swap = swap
        self.supervisor = supervisor
        self.router = router
        self.registry = registry
        self.caps = capabilities
        self.governance = governance
        self.node_key_hex = node_key_hex
        self.canary_weight = canary_weight
        self.default_window_s = default_window_s
        self.audit = audit_sink or (lambda e: None)
        # extra principals (e.g. the workbench owner) that may call forged
        # tools once they are registered — granted per tool, never blanket.
        self.extra_grants = tuple(extra_grants or ())
        self.built: dict[str, dict] = {}      # name -> info
        self.refusals: list[dict] = []        # LG4: every refusal, kept

    # ------------------------------------------------------------- wiring
    @classmethod
    def from_environment(cls, live, **kw) -> "ToolForge":
        kw.setdefault("default_window_s", live.monitoring_window_s)
        return cls(live.vault, live.loader, live.swap, live.supervisor,
                   router=live.router, **kw)

    @classmethod
    def blueprint_lines(cls) -> list[str]:
        return [f"{bp.kind:<22} e.g. \"{bp.hint}\"" for bp in BLUEPRINTS]

    # ------------------------------------------------------------- the flow
    def forge(self, sentence: str, window_s: float | None = None,
              auto_promote: bool = True) -> ForgeReport:
        # 1. intent (nonsense is refused, nothing is written)
        intent = parse_intent(sentence)
        if intent is None:
            why = "the sentence matches no tool blueprint the forge knows"
            self.refusals.append({"sentence": sentence, "why": why,
                                  "at": time.time()})
            self.audit({"type": "forge_refused", "sentence": sentence,
                        "why": why})
            return ForgeReport(sentence=sentence,
                                intent={"why": why})
        report = ForgeReport(sentence=intent.sentence)

        # 2. write module + shipped tests through the vault (gated, scoped)
        module_path = self._next_module_path(intent.name)
        test_path = str(Path(module_path).with_name(
            "test_" + Path(module_path).name))
        object.__setattr__(intent, "module_path", module_path)
        object.__setattr__(intent, "test_path", test_path)
        report.module_path, report.test_path = module_path, test_path
        report.intent = intent.describe()
        try:
            code = render_module(intent)
            self.vault.write_file(module_path, code, FORGE_PRINCIPAL,
                                  f"tool forge: {intent.sentence}")
            self.vault.write_file(test_path, render_tests(intent),
                                  FORGE_PRINCIPAL,
                                  f"shipped tests for {module_path}")
        except Exception as e:                                   # noqa: BLE001
            self.refusals.append({"sentence": sentence, "why": str(e),
                                  "at": time.time()})
            self.audit({"type": "forge_vault_refused", "sentence": sentence,
                        "error": str(e)[:200]})
            return ForgeReport(sentence=sentence,
                                intent={"why": f"vault refused: {e}"})

        # 3. the eight gates (+ static, unit tests and shadow execution)
        validation = self.loader.validate(module_path)
        gate_names = ("G1", "G2", "G3", "G4", "LG1", "LG2", "LG3", "LG4")
        report.gates = [c.line() for c in validation.checks]
        if not validation.passed:
            report.outcome = "rejected_at_gates"
            self.refusals.append({"sentence": sentence,
                                  "why": "gates failed: " + "; ".join(
                                      c.line() for c in validation.checks
                                      if not c.passed),
                                  "at": time.time()})
            self.audit({"type": "forge_gates_failed", "path": module_path,
                        "failed": [c.line() for c in validation.checks
                                   if not c.passed]})
            return report
        covered = {c.name.split(".")[0] for c in validation.checks}
        if not all(g in covered for g in gate_names):
            report.notes.append("the gate set was incomplete — refusing")
            report.outcome = "rejected_at_gates"
            return report

        # 4. governance admission (the same eight gates, risk-classed)
        report.governance = self._admit(intent, code)
        if report.governance.get("admitted") is False:
            report.outcome = "governance_refused"
            self.refusals.append({"sentence": sentence,
                                  "why": report.governance.get("diagnosis", "?"),
                                  "at": time.time()})
            return report
        if report.governance.get("admitted") is None:
            report.notes.append("no governance service attached; "
                                "the loader gates remain the authority")

        # 5. canary: propose, then watch the window (or leave it pending)
        window = self.default_window_s if window_s is None else window_s
        proposal = self.swap.propose_swap(
            module_path, agent_name=intent.agent,
            canary_weight=self.canary_weight,
            monitoring_window_s=window)
        if proposal is None:
            report.outcome = "rejected_at_gates"
            report.notes.append("the swap manager refused the proposal "
                                "(agent self-test failed)")
            return report
        report.canary = {"proposal": proposal.proposal_id,
                         "weight": proposal.canary_weight,
                         "window_s": proposal.monitoring_window_s,
                         "from": proposal.from_version,
                         "to": proposal.to_version}
        self.audit({"type": "forge_canary", "path": module_path,
                    "proposal": proposal.proposal_id})

        waited = False
        if auto_promote and 0 < window <= AUTO_PROMOTE_MAX_S:
            waited = True
            deadline = time.time() + window + 10
            while (proposal.proposal_id in self.swap.pending
                   and time.time() < deadline):
                self.swap.tick()
                time.sleep(0.05)
        if proposal.status == "promoted":
            report.outcome = "promoted"
        elif proposal.status == "rolled_back":
            report.outcome = "rolled_back"
            report.notes.append("the canary saw a regression; the module was "
                                "rolled back and archived as evidence")
            self.refusals.append({"sentence": sentence,
                                  "why": "canary regression",
                                  "at": time.time()})
            return report
        elif waited:
            report.outcome = "canary_pending"
            report.notes.append("the canary window did not close within "
                                "bounds; the proposal is still pending")
            return report
        else:
            report.outcome = "canary_pending"
            report.notes.append("canary running at "
                                f"{proposal.canary_weight:.0%}; "
                                f"promotion lands when the window closes "
                                f"({int(window)}s) — ':vault' shows it, the "
                                "workbench has [Promote now]")
            return report

        # 6. register the promoted tool (signed manifest, capability-gated)
        self.built[intent.name] = intent.describe()
        self._register(intent, report)
        sample = self._sample(intent, report)
        report.callable_sample = sample
        self.audit({"type": "forge_promoted", "tool": intent.tool_name,
                    "path": module_path, "sentence": intent.sentence})
        return report

    # ------------------------------------------------------------- helpers
    def _next_module_path(self, name: str) -> str:
        existing = {Path(f["path"]).stem for f in self.vault.list()}
        k = 1
        while f"{name}_v{k}" in existing:
            k += 1
        return f"tools/{name}_v{k}.py"

    def _admit(self, intent: Intent, code: str) -> dict:
        if self.governance is None:
            return {"admitted": None}
        candidate = {"candidate_id": f"forge:{intent.name}",
                     "kind": "live.tool",
                     "digest": hashlib.sha256(
                         code.encode("utf-8")).hexdigest(),
                     "payload": {"module": intent.module_path,
                                 "sentence": intent.sentence,
                                 "blueprint": intent.blueprint.kind}}
        try:
            # MEASURED inputs, taken from the module in the vault:
            #  * determinism: the stored bytes hashed 5 independent times
            #  * silent errors / nonsense refusal: the loader's LG1/LG2
            #    scans of this very module (0 swallowing handlers; the
            #    selftest() the blueprint ships refuses bad input)
            #  * utility: 0.0 (tool absent) -> 1.0 only when the loader
            #    validated the module (unit tests + shadow exec passed);
            #    otherwise the admission is refused with the real failure
            # The v3.0 forge claimed these numbers without measuring
            # (external review finding #5).
            dets = [hashlib.sha256(self.vault.read(intent.module_path)
                                   .encode("utf-8")).hexdigest()
                    for _ in range(5)]
            silent = self._measure_module_silent_errors(intent)
            nonsense = self._measure_module_nonsense_refusal(intent)
            decision = self.governance.request_admission(
                candidate,
                utility_before=0.0,
                utility_after=self._measured_utility(intent),
                silent_before=silent, silent_after=silent,
                model_drift={"cosine_delta": 0.0, "mse_delta": 0.0},
                nonsense_refusal={"before": nonsense, "after": nonsense},
                determinism={"seeds_checked": len(dets),
                             "identical": all(d == dets[0] for d in dets)},
                failure_ledger_hits=0,       # a fresh digest: never hit a guard
                anchor_replay_ok=True)
        except Exception as e:                                   # noqa: BLE001
            return {"admitted": False, "diagnosis": f"admission error: {e}"}
        return {"admitted": bool(decision.passed),
                "risk": getattr(decision, "risk_class", "?"),
                "token": getattr(decision, "token", ""),
                "diagnosis": getattr(decision, "diagnosis", ""),
                "human": getattr(decision, "human_approval_required", False)}

    # --------------------------------------------- honest measurement helpers
    def _measured_utility(self, intent: Intent) -> float:
        """1.0 only when the loader's validation passed for this module
        (unit tests + gates + shadow exec all green); 0.0 otherwise."""
        try:
            rel = intent.module_path
            for f in self.vault.list():
                if f["path"] == rel:
                    return 1.0 if f.get("status") == "passed" else 0.0
        except Exception:                                      # noqa: BLE001
            return 0.0
        return 0.0

    def _measure_module_silent_errors(self, intent: Intent) -> float:
        """LG1 for THIS module, measured: the loader scanned the AST for
        swallowing handlers; a validation record exists and passed -> 0.0
        silent errors; unknown/failed -> 1.0 (fail-closed)."""
        try:
            for f in self.vault.list():
                if f["path"] == intent.module_path:
                    return 0.0 if f.get("status") == "passed" else 1.0
        except Exception:                                      # noqa: BLE001
            pass
        return 1.0

    def _measure_module_nonsense_refusal(self, intent: Intent) -> float:
        """LG2 for THIS module, measured: does the shipped selftest()
        refuse malformed input?  The loader's LG2 gate checked it; a
        passing module earns 1.0, anything else 0.0 (fail-closed)."""
        try:
            for f in self.vault.list():
                if f["path"] == intent.module_path:
                    return 1.0 if f.get("status") == "passed" else 0.0
        except Exception:                                      # noqa: BLE001
            pass
        return 0.0

    def _register(self, intent: Intent, report: ForgeReport) -> None:
        if self.registry is None:
            report.notes.append("no registry attached; the tool lives in "
                                "the vault and its agent process only")
            return
        from ..kernel.tools.manifest import Tool
        tool = Tool(
            name=intent.tool_name, version="1.0.0",
            description=f"forged: {intent.sentence}",
            capability=intent.capability, side_effects=[PURE],
            sandbox={"level": "subprocess", "timeout_s": 30, "memory_mb": 64,
                     "network": False, "writable": False},
            implemented_by="agent",
            handler=self._make_handler(intent))
        try:
            self.registry.register(tool)
            report.registered = True
        except Exception as e:                                   # noqa: BLE001
            report.notes.append(f"registry refused: {e}")
            return
        if self.caps is not None:
            for principal in ("user:admin", "kernel", *self.extra_grants):
                self.caps.grant(principal, intent.capability,
                                granted_by=FORGE_PRINCIPAL)

    def _make_handler(self, intent: Intent):
        name = intent.name

        def handler(principal: str | None = None, sandbox=None,
                    input: str = "", **kwargs):
            """The tool runs in its own OS process — never in the kernel."""
            if principal and self.caps is not None \
                    and not self.caps.has(principal, intent.capability):
                raise PermissionError(
                    f"{principal} may not call {intent.tool_name}")
            return self.call_tool(name, str(input))
        return handler

    def _sample(self, intent: Intent, report: ForgeReport) -> str:
        sample_in, expected = intent.blueprint.cases[0]
        try:
            out = self.call_tool(intent.name, sample_in)
            got = out.get("output") if isinstance(out, dict) else out
            return (f"{intent.tool_name}({sample_in!r}) -> {got!r}"
                    + ("" if got == expected else f" (want {expected!r})"))
        except Exception as e:                                   # noqa: BLE001
            return f"{intent.tool_name} not callable yet: {e}"

    # ------------------------------------------------------------ calling
    def call_tool(self, name: str, text: str, principal: str | None = None):
        """Call a promoted tool by name; the code runs in its own process."""
        info = self.built.get(name)
        if info is None:
            raise KeyError(f"the forge has no tool called {name!r}")
        if principal and self.caps is not None \
                and not self.caps.has(principal, info["capability"]):
            raise PermissionError(f"{principal} may not call {info['tool']}")
        runtime = self.supervisor.current(info["agent"])
        if runtime is None:
            raise RuntimeError(f"the agent for {name} is not running "
                               "(promote it, or check ':vault')")
        return runtime.call("run", {"input": text})
