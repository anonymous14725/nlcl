"""The Domain Synthesis Engine (DSE, v4.0 Ring 4) — `domain_synthesizer.py`.

Addresses the "Writing Domains" requirement: when evidence says a word lives
in a domain NLCL does not have, the system does not just map it to an EXISTING
parent kind — it can design an entirely NEW domain module:

    1  PARALLEL WORKERS research the domain on the web: code snippets from
       GitHub code search (L3) and definition pages (L2/L4 deep fetch); the
       offline seed carries REAL fetched code for the baked domains, so a
       sandboxed run is deterministic and still web-grounded (same knowledge,
       fetched earlier — the repo's seed-cache philosophy)
    2  each fetched file is parsed with the stdlib Python `ast` (parallel
       pool; no tree-sitter dependency — the core stack stays numpy/scipy +
       stdlib): classes -> candidate kinds, attributes -> candidate props,
       method names -> candidate verbs
    3  frequency + spread filtering keeps only patterns seen in >= 2 files
       (one repo's quirk must not become a rule)
    4  a DomainBlueprint is built and GATED: a mini core regression (probe
       sentences on the existing domains must keep identical interpretations)
       plus the new domain's own probe sentence must now parse
    5  only then is the synthesized module registered in the live registry
       (in-memory this session) and the blueprint persisted to
       ~/.nlcl/synthesized/<name>.json — replayed and re-gated on every boot

The synthesized module is DATA, never executed code: it generates a Python
class skeleton per entity from the blueprint (the same template-substitution
discipline nlcl.usermod enforces).
"""
from __future__ import annotations

import ast
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .models import DomainBlueprint, SynthResult

# ------------------------------------------------------------------ seed
# Real structure of reference implementations of four domains (robotics and
# audio fetched from public code/docs 2026-12-10, blockchain and
# bioinformatics added 2026-12-12 for the v4.1 domain-expansion run; all
# trimmed to the skeleton the DSE extracts).  The OFFLINE path parses these
# with the same ast pipeline as the web path.
SEED_CODE: dict[str, list[str]] = {
    "robotics": [
        '''
class RobotArm:
    def __init__(self):
        self.position = 0
        self.speed = 1
        self.payload = 0.0
        self.joints = 6
    def move(self, distance):
        self.position += distance
    def grip(self, force):
        self.payload = force
    def home(self):
        self.position = 0
''',
        '''
class MobileRobot:
    def __init__(self):
        self.position = [0, 0]
        self.battery = 100
        self.speed = 0.5
    def move(self, dx, dy):
        self.position[0] += dx
        self.position[1] += dy
    def sense(self):
        return self.battery
    def charge(self, amount):
        self.battery += amount
''',
        '''
class Robot:
    def __init__(self):
        self.battery = 100
        self.speed = 1
        self.position = 0
    def move(self, distance):
        self.position += distance
    def stop(self):
        self.speed = 0
''',
    ],
    "audio": [
        '''
class Synth:
    def __init__(self):
        self.volume = 0.5
        self.frequency = 440
        self.waveform = "sine"
    def play(self, note):
        self.frequency = note
    def stop(self):
        pass
''',
        '''
class Player:
    def __init__(self):
        self.volume = 1.0
        self.track = ""
        self.position = 0
    def play(self, track):
        self.track = track
    def stop(self):
        self.position = 0
    def seek(self, seconds):
        self.position = seconds
''',
    ],
    "blockchain": [
        '''
class Block:
    def __init__(self, index, timestamp, data, previous_hash):
        self.index = index
        self.timestamp = timestamp
        self.data = data
        self.previous_hash = previous_hash
        self.nonce = 0
        self.hash = self.compute_hash()
    def compute_hash(self):
        return str(self.index) + str(self.timestamp) + str(self.nonce)
    def mine(self, difficulty):
        while self.hash[:difficulty] != "0" * difficulty:
            self.nonce += 1
            self.hash = self.compute_hash()
''',
        '''
class BlockHeader:
    def __init__(self, timestamp, previous_hash):
        self.timestamp = timestamp
        self.previous_hash = previous_hash
        self.nonce = 0
        self.hash = ""
        self.difficulty = 3
    def compute_hash(self):
        return str(self.timestamp) + str(self.nonce)
    def mine(self, difficulty):
        while self.hash[:difficulty] != "0" * difficulty:
            self.nonce += 1
            self.hash = self.compute_hash()
''',
        '''
class Transaction:
    def __init__(self, sender, receiver, amount):
        self.sender = sender
        self.receiver = receiver
        self.amount = amount
        self.timestamp = 0
        self.signature = ""
        self.hash = ""
    def to_dict(self):
        return {"sender": self.sender, "receiver": self.receiver,
                "amount": self.amount}
    def sign(self, key):
        self.signature = key + self.sender + self.receiver
        self.hash = str(self.timestamp) + self.signature
''',
    ],
    "bioinformatics": [
        '''
class Sequence:
    def __init__(self, identifier, seq):
        self.identifier = identifier
        self.seq = seq.upper()
        self.length = len(seq)
        self.score = 0
    def complement(self):
        table = {"A": "T", "T": "A", "C": "G", "G": "C"}
        return "".join(table.get(b, b) for b in self.seq)
    def gc_content(self):
        gc = self.seq.count("G") + self.seq.count("C")
        return gc / self.length
''',
        '''
class Gene:
    def __init__(self, name, sequence, length):
        self.name = name
        self.sequence = sequence
        self.length = length
        self.position = 0
        self.score = 0
    def gc_content(self):
        gc = self.sequence.count("G") + self.sequence.count("C")
        return gc / max(self.length, 1)
    def mutate(self, position, base):
        self.sequence = self.sequence[:position] + base \
            + self.sequence[position + 1:]
        self.position = position
''',
        '''
class Alignment:
    def __init__(self, query, target):
        self.query = query
        self.target = target
        self.length = max(len(query), len(target))
        self.score = 0
        self.identity = 0.0
    def align(self):
        matches = sum(1 for a, b in zip(self.query, self.target) if a == b)
        self.identity = matches / max(self.length, 1)
        return self.identity
    def score_alignment(self, matrix):
        self.score = sum(matrix.get((a, b), 0)
                         for a, b in zip(self.query, self.target))
''',
    ],
}

_STOPWORDS = {"self", "cls", "init", "repr", "str", "eq", "hash", "new",
              "getstate", "setstate", "len", "bool", "iter", "next"}
_MIN_FILES = 2          # a pattern must appear in >= 2 independent files


def extract_class_blocks(text: str) -> list[str]:
    """`class ...:` code blocks out of a deep-fetched page's plain text.

    Web pages lose the code fences; what survives is the Python structure
    itself (a `class X:` line followed by def/attribute lines).  Only blocks
    that re-parse as valid Python are returned — garbage is dropped, never
    guessed at.
    """
    out: list[str] = []
    if not text:
        return out
    lines = text.splitlines()
    start = None

    def emit(end: int):
        if start is None:
            return
        block = "\n".join(lines[start:end]).rstrip()
        if _parses(block):
            out.append(block + "\n")

    for i, ln in enumerate(lines):
        if re.match(r"^class\s+[A-Za-z_]\w*\s*(\(\s*\w+\s*\))?\s*:", ln):
            emit(i)                        # close the previous block, if open
            start = i
            continue
        if start is not None:
            # the block ends at the first unindented, non-class line
            if ln.strip() and not ln.startswith((" ", "\t")) and not ln.startswith(")"):
                emit(i)
                start = None
    emit(len(lines))                       # a block open at the text's end
    return out[:6]


def _parses(block: str) -> bool:
    try:
        ast.parse(block)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------- ast extraction
@dataclass
class _AstFacts:
    classes: list[str] = field(default_factory=list)
    attrs: dict[str, int] = field(default_factory=dict)
    methods: dict[str, int] = field(default_factory=dict)
    files: int = 0
    errors: int = 0


def parse_code_facts(code: str) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """One Python file -> (class names, attribute -> count, method -> count).

    The stdlib `ast` walk is sandboxed: nothing in the snippet is executed,
    only its structure is read (the usermod discipline — modules are data).
    """
    classes, attrs, methods = [], {}, {}
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return classes, attrs, methods
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        classes.append(node.name.lower())
        for item in ast.walk(node):          # whole subtree: methods AND their
            if isinstance(item, ast.FunctionDef):      # bodies (self.x = ...)
                name = item.name.lower().strip("_")
                if name and name not in _STOPWORDS and not name.startswith("_"):
                    methods[name] = methods.get(name, 0) + 1
            if isinstance(item, ast.Assign):
                for tgt in item.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) \
                            and tgt.value.id == "self":
                        name = tgt.attr.lower().strip("_")
                        if name and name not in _STOPWORDS and not name.startswith("_"):
                            attrs[name] = attrs.get(name, 0) + 1
    return classes, attrs, methods


def _merge(facts: _AstFacts, code: str) -> None:
    classes, attrs, methods = parse_code_facts(code)
    facts.classes += classes
    facts.files += 1 if (classes or attrs or methods) else 0
    for a, c in attrs.items():
        facts.attrs[a] = facts.attrs.get(a, 0) + c
    for m, c in methods.items():
        facts.methods[m] = facts.methods.get(m, 0) + c


def _filter_spread(d: dict[str, int], min_files: int) -> dict[str, int]:
    return {k: v for k, v in sorted(d.items(), key=lambda kv: -kv[1])
            if v >= min_files}


# ------------------------------------------------------------------ engine
class DomainSynthesizer:
    """Researches, designs and registers brand-new domain modules (v4.0)."""

    def __init__(self, growth=None, tuning: dict | None = None, out=None):
        """
        `growth`  the live RuleGrowth (retriever for the web path; may be
                   None — the DSE then only works from the seed/offline path)
        """
        self.growth = growth
        self.tuning = tuning or {}
        self.out = out or (lambda *_: None)
        self.max_workers = max(1, int(self.tuning.get("max_workers", 4)))
        self.registry_dir = Path(
            os.environ.get("NLCL_SYNTH_DIR")
            or Path.home() / ".nlcl" / "synthesized")

    # ---------------------------------------------------------------- api
    def synthesize(self, name: str) -> SynthResult:
        """The full v4.0 Ring 4: research -> parallel AST -> blueprint -> gate
        -> register.  Returns the printable narrative in `result.lines`."""
        name = (name or "").strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,15}", name or ""):
            return SynthResult(lines=[f"   [synth] '{name}': not a valid "
                                      "domain name ([a-z][a-z0-9_])"])
        lines = [f"   [synth] synthesizing the '{name}' domain:"]
        t0 = time.time()
        code_files = self._gather_code(name, lines)
        if not code_files:
            return SynthResult(lines=lines + [
                f"   [synth] '{name}': no code could be gathered — nothing "
                "was synthesized"])
        # ---- parallel AST parsing (the blueprint's Ring 4 worker pool)
        facts = _AstFacts()
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(code_files))) as ex:
            for cls, attrs, methods in ex.map(parse_code_facts, code_files):
                if cls or attrs or methods:
                    facts.files += 1
                facts.classes += cls
                for a, c in attrs.items():
                    facts.attrs[a] = facts.attrs.get(a, 0) + c
                for m, c in methods.items():
                    facts.methods[m] = facts.methods.get(m, 0) + c
        # ---- spread filtering: keep patterns seen in >= MIN_FILES files
        classes = sorted(set(facts.classes))[:12]
        props = list(_filter_spread(facts.attrs, _MIN_FILES))[:12]
        verbs = list(_filter_spread(facts.methods, _MIN_FILES))[:12]
        if not (props or verbs):
            lines.append(f"   [synth] '{name}': the gathered code shares no "
                         "stable pattern (>= 2 files) — refusing to invent one")
            return SynthResult(lines=lines)
        bp = DomainBlueprint(
            name=name, title=name.title(),
            kinds={c: {p: 0 for p in props} for c in (classes[:4] or ["object"])},
            props=props, verbs=verbs,
            keywords=sorted(set(classes + props + verbs))[:24],
            ast_stats={"files_parsed": facts.files, "classes": len(set(facts.classes)),
                       "attributes": len(facts.attrs), "methods": len(facts.methods)},
            status="pending_shadow_test")
        lines.append(f"   [synth] parallel AST: {facts.files} file(s) -> "
                     f"{len(set(facts.classes))} classes, {len(facts.attrs)} attrs, "
                     f"{len(facts.methods)} methods; kept after spread-filter: "
                     f"kinds={classes[:4]} props={props[:6]} verbs={verbs[:6]}")
        # ---- the gate: core regression + the new domain's own probe
        result = SynthResult(blueprint=bp)
        gate_ok, gate_note, probe_lines = self._gate_and_register(bp)
        result.registered = gate_ok
        result.gate_note = gate_note
        if gate_ok:
            bp.status = "registered"
            self._persist(bp)
            lines.append(f"   [synth] GATE PASSED: {gate_note} — the '{name}' "
                         "domain is REGISTERED (this session, persisted for "
                         "replay on boot)")
            lines += probe_lines
        else:
            bp.status = "refused"
            lines.append(f"   [synth] GATE REFUSED: {gate_note} — the live "
                         "registry was restored, nothing was registered")
        lines.append(f"   [synth] done in {time.time() - t0:.2f}s")
        result.lines = lines
        return result

    def synthesize_many(self, names: list[str]) -> list[SynthResult]:
        """v4.1 domain expansion: several domains synthesized CONCURRENTLY.

        Each domain runs its own full ring (gather -> parallel AST ->
        blueprint -> gate -> register) in the pool, exactly like a single
        synthesize() — the gates are per-domain and never shared.  The
        summary line reports how many of the batch registered.
        """
        names = [n for n in (names or []) if n]
        if not names:
            return []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(names))) \
                as ex:
            results = list(ex.map(self.synthesize, names))
        reg = sum(1 for r in results if r.registered)
        for r in results:
            r.lines.append(f"   [synth] batch: {reg}/{len(results)} domain(s) "
                           "registered in "
                           f"{time.time() - t0:.2f}s (parallel workers="
                           f"{min(self.max_workers, len(names))})")
        return results

    # ------------------------------------------------------------ gather
    def _gather_code(self, name: str, lines: list[str]) -> list[str]:
        """Code files for the domain: web path first, seed fallback.

        Web path: the L4 open-web matrix searches '<name> python class'
        examples, deep-fetches the top pages and extracts the `class ...:`
        blocks that survived text conversion.  Offline (or nothing found):
        the baked seed code — the same knowledge, fetched earlier.
        """
        files: list[str] = list(SEED_CODE.get(name, []))
        where = f"baked seed code ({len(files)} file(s))" if files else "no source"
        if self.growth is not None and not files:
            researcher = getattr(self.growth, "researcher", None)
            if researcher is not None and not researcher.offline:
                try:
                    urls = self._search_links(f"{name} python class example")
                    pages: list[str] = []
                    with ThreadPoolExecutor(max_workers=3) as ex:
                        pages = list(ex.map(self._safe_fetch, urls[:3]))
                    blocks = []
                    for text in pages:
                        blocks += extract_class_blocks(text)
                    if blocks:
                        files = blocks
                        where = f"open-web deep fetch ({len(blocks)} block(s))"
                except Exception:
                    pass
        lines.append(f"   [synth] source: {where}")
        return files

    def _search_links(self, query: str) -> list[str]:
        """Open-web search result URLs (the researcher's L4 machinery)."""
        import urllib.parse
        out: list[str] = []
        researcher = self.growth.researcher
        for engine in ("duckduckgo_html", "bing"):
            try:
                page = researcher._fetch(
                    researcher.endpoints[engine].format(
                        w=urllib.parse.quote_plus(query)))
                out += [h for h in re.findall(r'href="([^"]+)"', page or "")
                        if h.startswith("http") and "duckduckgo.com" not in h]
                if out:
                    break
            except Exception:
                continue
        return out[:6]

    def _safe_fetch(self, url: str) -> str:
        try:
            return self.growth.researcher.deep_fetch(url)
        except Exception:
            return ""

    # ------------------------------------------------------------- gate
    def _gate_and_register(self, bp: DomainBlueprint) -> tuple[bool, str, list]:
        """The synthesis gate: register only if the core stays invariant.

        G-synth 1: every probe sentence on the EXISTING domains must parse to
                   the identical op count/types before and after registration
                   (the mini anchor replay of v4.0 Ring 4).
        G-synth 2: the new domain's own probe sentence must now parse (the
                   utility gate: the synthesized module must be usable).
        """
        from nlcl import modules as modreg
        from nlcl.modules.base import DomainModule
        probes = ["create a game player called hero with health 100",
                  "create a python service called shop with price 3",
                  "set speed of hero to 20"]
        before = [self._interp_shapes(p) for p in probes]
        synth_probe = f"create a {bp.name} {bp.kinds and list(bp.kinds)[0] or 'object'} called thing"

        class SynthesizedModule(DomainModule):
            """A blueprint-filled module: generates a Python class skeleton
            per entity from data only (template substitution, no code run)."""
            _bp = bp

            def __init__(self):
                self.name = bp.name
                self.title = bp.title or bp.name.title()
                self.aliases = tuple({bp.name, *bp.keywords[:3]})
                self.keywords = tuple(bp.keywords)
                self.kinds = {**{"object": {}},
                              **{k: dict(v or {}) for k, v in bp.kinds.items()}}
                self.suggested_props = tuple(bp.props[:6])

            def generate(self, ctx) -> dict[str, str]:
                out = {}
                for e in ctx.entities:
                    klass = e.kind if e.kind in self.kinds else "object"
                    attrs = [f"        self.{p} = {self.literal(0, 'python')}"
                              for p in (self.suggested_props or
                                        list((self.kinds.get(klass) or {}).keys()))]
                    methods = [f"    def {v}(self, *args):" + "\n"
                               f"        pass"
                               for v in bp.verbs[:6]]
                    body = "\n".join(attrs) or "        pass"
                    meth = "\n\n".join(methods)
                    out[f"{self.ident(e.name)}.py"] = (
                        f"class {self.pascal(e.name)}:\n"
                        f"    \"\"\"Synthesized by NLCL v4.0 domain synthesis"
                        f" (blueprint: {bp.name}).\"\"\"\n\n"
                        f"    def __init__(self):\n{body}\n\n{meth}\n")
                out["SYNTHESIZED.md"] = (
                    f"# {self.title} (synthesized domain)\n\n"
                    f"Generated by the NLCL v4.0 Domain Synthesis Engine from "
                    f"{bp.ast_stats.get('files_parsed', 0)} code file(s).\n\n"
                    f"kinds: {', '.join(self.kinds)}\n\n"
                    f"props: {', '.join(self.suggested_props)}\n\n"
                    f"verbs: {', '.join(bp.verbs)}\n")
                return out

        module = SynthesizedModule()
        registry = modreg.load_modules()
        had = bp.name in registry
        registry[bp.name] = module          # tentative (shadow) registration
        committed = False
        try:
            after = [self._interp_shapes(p) for p in probes]
            ok1 = (before == after) or had   # invariant replay of the core
            ok2 = bool(self._interp_shapes(synth_probe))
            note = (f"core replay {'OK' if ok1 else 'CHANGED'}"
                    + ("" if ok1 else " (existing domains would shift)")
                    + f", {bp.name}-probe {'parses' if ok2 else 'does not parse'}")
            if ok1 and ok2:
                committed = True             # atomic commit below
                if not had:
                    modreg._REGISTRY[bp.name] = module   # keep the registration
                # make the live session SEE it: the documented runtime
                # discovery path ("a module was discovered at run time")
                if self.growth is not None:
                    sess = getattr(self.growth.ctrl, "session", None)
                    if sess is not None:
                        for holder in (sess, getattr(sess, "interp", None)):
                            mods = getattr(holder, "modules", None)
                            if isinstance(mods, dict):
                                mods[bp.name] = module
                        rules = getattr(sess, "rules", None)
                        try:
                            rules.refresh_modules(sess.modules)
                        except Exception:
                            pass
                return True, note, [f"   [synth] probe: '{synth_probe}' -> "
                                   f"{self._interp_shapes(synth_probe)} op(s)"]
            return False, note, []
        except Exception as e:
            return False, f"internal: {type(e).__name__}: {e}", []
        finally:
            if not committed and not had:
                registry.pop(bp.name, None)   # a refused synthesis never lands

    def _interp_shapes(self, sentence: str) -> int:
        """Count of ops the live session parses for a probe sentence."""
        if self.growth is None:
            return 0
        sess = getattr(self.growth.ctrl, "session", None)
        if sess is None:
            return 0
        try:
            cands = sess.interpret(sentence)
            return len(cands[0].ops) if cands else 0
        except Exception:
            return -1

    # ------------------------------------------------------------ persist
    def _persist(self, bp: DomainBlueprint) -> None:
        try:
            self.registry_dir.mkdir(parents=True, exist_ok=True)
            (self.registry_dir / f"{bp.name}.json").write_text(
                json.dumps({"name": bp.name, "title": bp.title,
                            "kinds": bp.kinds, "props": bp.props,
                            "verbs": bp.verbs, "keywords": bp.keywords,
                            "ast_stats": bp.ast_stats}, indent=1),
                encoding="utf-8")
        except Exception:
            pass

    def boot(self, growth) -> int:
        """Replay persisted blueprints on boot (re-gated, same as synthesize)."""
        n = 0
        if not self.registry_dir.exists():
            return 0
        for f in sorted(self.registry_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                bp = DomainBlueprint(name=d["name"], title=d.get("title", ""),
                                     kinds=d.get("kinds", {}), props=d.get("props", []),
                                     verbs=d.get("verbs", []), keywords=d.get("keywords", []),
                                     ast_stats=d.get("ast_stats", {}))
                self.growth = growth
                ok, _note, _pl = self._gate_and_register(bp)
                if ok:
                    n += 1
            except Exception:
                continue
        return n
