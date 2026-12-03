"""User-authored modules: written in plain English, trained and tested by NLCL, then enabled.

A user module is DATA, never code:  kinds + properties + other names (synonyms) + output templates + tests.
It lives in a readable folder you can edit and keep in git:

    nlcl_modules/<name>/module.toml     the spec (the source of truth; sentences only *produce* it)
    nlcl_modules/<name>/lexicon.tsv     what training learned (extra rewrites)
    nlcl_modules/<name>/status.json     draft | trained | passed | failed + metrics + spec hash

Life cycle (enforced; a module that has not passed is never loaded):

    :module new NAME          write a skeleton
    :module say <sentence>    describe the module in English (kinds, synonyms, outputs, tests)
    :module check             static validation (names, protected words, paths, templates)
    :module train             1 000 000-sentence corpus -> tokens, then full training epochs
    :module test              gate: user tests + held-out accuracy + core regression + build check
    :module enable            only if the gate passed for exactly this spec

Sandbox: no code of the module is ever executed.  Output templates are filled by plain substitution
({name} {ident} {kind} {prop:pressure} ...), output paths must be relative and stay inside the build
folder, and every size is capped.  Editing module.toml after the gate invalidates the pass (hash).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import tomllib
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from . import lexicon
from . import modules as modreg
from .modules.base import BuildContext, DomainModule

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}$")
IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
PATH_RE = re.compile(r"^[\w./{}\-:]+$")
PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)(?::([a-z][a-z0-9_]*))?\}")
ALLOWED_PLACEHOLDERS = {"name", "ident", "class_name", "kind", "props_json", "module", "project", "prop",
                        "entities", "count"}
MAX_KINDS, MAX_PROPS, MAX_SYNONYMS, MAX_OUTPUTS, MAX_TESTS = 64, 32, 400, 32, 200
MAX_TEMPLATE = 20_000
GATE = {"min_tests": 3, "heldout_accuracy": 0.90, "silent_error_rate": 0.05, "core_regression": 0.005}


PARAMS: dict[str, dict] = {}        # name -> weight overlay (params.json) of ENABLED user modules
WORDS: dict[str, frozenset] = {}    # name -> words that make a sentence "belong" to that module


def module_words(spec: "Spec") -> frozenset:
    ws = {spec.name, *spec.aliases, *spec.keywords, *spec.all_kind_names()}
    for table in (spec.kind_synonyms, spec.prop_synonyms):
        for words in table.values():
            ws.update(w for x in words for w in x.split())
    for props in spec.kinds.values():
        ws.update(props)
    ws.update(w for x in list(spec.kind_synonyms) + list(spec.prop_synonyms) for w in x.split())
    out = set()
    for w in ws:
        out |= {w, w + "s"}
    return frozenset(out)


def params_for(text: str, base: dict, state=None) -> dict:
    """The weight parameters for one sentence: the module's own overlay when the sentence is about that module
    (a module word in it, or an entity of that module named in it), the shared base parameters otherwise."""
    if not PARAMS:
        return base
    words = set(re.findall(r"[a-z_][a-z0-9_]*", text.lower()))
    for name, overlay in PARAMS.items():
        hit = bool(words & WORDS.get(name, frozenset()))
        if not hit and state is not None:
            for w in words:
                e = state.resolve(w) if hasattr(state, "resolve") else None
                if e is not None and getattr(e, "domain", None) == name:
                    hit = True
                    break
        if hit:
            return {**base, **overlay}
    return base


def modules_dir() -> Path:
    return Path(os.environ.get("NLCL_MODULES_DIR") or Path.cwd() / "nlcl_modules")


class SpecError(ValueError):
    pass


# ================================================================================================ spec
@dataclass
class Spec:
    name: str
    title: str = ""
    aliases: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    kinds: dict[str, dict] = field(default_factory=dict)             # kind -> {prop: default}
    kind_synonyms: dict[str, list[str]] = field(default_factory=dict)
    prop_synonyms: dict[str, list[str]] = field(default_factory=dict)
    outputs: list[dict] = field(default_factory=list)                # {path, each, template}
    tests: list[dict] = field(default_factory=list)                  # {say, context, expect, expect_file}

    # ------------------------------------------------------------------ io
    @classmethod
    def from_toml(cls, text: str) -> "Spec":
        try:
            d = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise SpecError(f"module.toml is not valid TOML: {e}") from e
        m = d.get("module", {})
        syn = d.get("synonyms", {})
        return cls(name=str(m.get("name", "")), title=str(m.get("title", "")),
                   aliases=[str(x).lower() for x in m.get("aliases", [])],
                   keywords=[str(x).lower() for x in m.get("keywords", [])],
                   kinds={str(k): dict(v) for k, v in d.get("kinds", {}).items()},
                   kind_synonyms={str(k): [str(x).lower() for x in v] for k, v in syn.get("kind", {}).items()},
                   prop_synonyms={str(k): [str(x).lower() for x in v] for k, v in syn.get("prop", {}).items()},
                   outputs=[dict(o) for o in d.get("output", [])], tests=[dict(t) for t in d.get("test", [])])

    def to_toml(self) -> str:
        q = lambda s: json.dumps(s, ensure_ascii=False)                       # noqa: E731
        ql = lambda xs: "[" + ", ".join(q(x) for x in xs) + "]"               # noqa: E731
        out = ["# NLCL module - generated from sentences, edit freely (then run :module train / :module test)",
               "[module]", f"name = {q(self.name)}", f"title = {q(self.title or self.name.title())}",
               f"aliases = {ql(self.aliases)}", f"keywords = {ql(self.keywords)}", ""]
        for k, props in self.kinds.items():
            out.append(f"[kinds.{k}]")
            for p, v in props.items():
                out.append(f"{p} = {json.dumps(v)}")
            out.append("")
        if self.kind_synonyms:
            out.append("[synonyms.kind]")
            out += [f"{k} = {ql(v)}" for k, v in self.kind_synonyms.items()]
            out.append("")
        if self.prop_synonyms:
            out.append("[synonyms.prop]")
            out += [f"{k} = {ql(v)}" for k, v in self.prop_synonyms.items()]
            out.append("")
        for o in self.outputs:
            out += ["[[output]]", f"path = {q(o['path'])}", f"each = {q(o['each'])}"]
            tpl = o.get("template", "")
            out.append("template = '''\n" + tpl + "'''" if "'''" not in tpl else f"template = {q(tpl)}")
            out.append("")
        for t in self.tests:
            out += ["[[test]]", f"say = {q(t['say'])}"]
            if t.get("context"):
                out.append(f"context = {ql(t['context'])}")
            out.append(f"expect = {ql(t.get('expect', []))}")
            if t.get("expect_file"):
                out.append(f"expect_file = {ql(t['expect_file'])}")
            out.append("")
        return "\n".join(out)

    def digest(self) -> str:
        return hashlib.sha256(self.to_toml().encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------ names
    def all_kind_names(self) -> set[str]:
        return {k.lower() for k in self.kinds}


@lru_cache(maxsize=1)
def parser_words() -> frozenset[str]:
    """Every word the parsers mention in their patterns (triggers like start/changes/pressed, structure words like
    called/named/with ...).  A user module may not redefine them: this is what 'start -> run' would have broken."""
    words: set[str] = set()
    here = Path(__file__).parent
    for f in ("parser.py", "shell.py", "fuzzy.py", "tokens.py", "weights.py", "interpreter.py"):
        p = here / f
        if p.exists():
            for lit in re.findall(r"""(?:r|f|rf|fr)?(?:"[^"\n]*"|'[^'\n]*')""", p.read_text(encoding="utf-8")):
                words.update(w for w in re.findall(r"[a-z]{2,}", lit.lower()))
    return frozenset(words)


def protected_words(exclude: str | None = None, strict: bool = True) -> set[str]:
    """Words that already mean something: a user module may not redefine them."""
    from .tokens import ATOMIC
    from .weights import COMMON_PROPS
    stop = set("""a an the and or but if then else of in on at to for from by with without into onto over under up
        down out off it its this that is are was be do does have has i me my we you your he she they them not no so as
        than too very can should would may must will just also only what which who when where why how all each any""".split())
    prot = stop | (set(parser_words()) if strict else set()) | {w.lower() for ws in ATOMIC.values() for w in ws} | {p.lower() for p in COMMON_PROPS}
    for m in modreg.load_modules().values():
        if m.name == exclude:
            continue
        prot |= {k.lower() for k in m.kinds} | {k.lower() for k in m.keywords} | {a.lower() for a in (m.name, *m.aliases)}
    return prot


def validate(spec: Spec, *, existing_ok: bool = False) -> tuple[list[str], list[str]]:
    """-> (errors, warnings).  Errors block training; warnings are shown."""
    err, warn = [], []
    if not NAME_RE.match(spec.name):
        err.append(f"module name {spec.name!r}: use 2-24 chars, a-z 0-9 _, starting with a letter")
    builtin = {m.name for m in modreg.load_modules().values() if not getattr(m, "is_user", False)}
    builtin |= {a for m in modreg.load_modules().values() if not getattr(m, "is_user", False) for a in m.aliases}
    if spec.name in builtin or any(a in builtin for a in spec.aliases):
        err.append(f"{spec.name!r} (or an alias) is already a built-in module / domain word")
    if not spec.kinds:
        err.append("the module has no kind yet (say: a kind called valve with properties pressure and open)")
    if len(spec.kinds) > MAX_KINDS:
        err.append(f"too many kinds ({len(spec.kinds)} > {MAX_KINDS})")
    prot = protected_words(exclude=spec.name) - {spec.name}
    prot_kinds = protected_words(exclude=spec.name, strict=False) - {spec.name}
    kinds = spec.all_kind_names()
    for k, props in spec.kinds.items():
        if not IDENT_RE.match(k):
            err.append(f"kind {k!r}: use a-z 0-9 _ only")
        if k in prot_kinds:
            err.append(f"kind {k!r} is already a word NLCL understands (core vocabulary or another module)")
        if len(props) > MAX_PROPS:
            err.append(f"kind {k!r}: too many properties")
        for p, v in props.items():
            if not IDENT_RE.match(p):
                err.append(f"kind {k!r}: property name {p!r} must be a-z 0-9 _")
            if isinstance(v, (dict, list)):
                err.append(f"kind {k!r}: property {p!r} default must be a number, text or true/false")
    props_all = {p for pr in spec.kinds.values() for p in pr}
    nsyn = 0
    seen: dict[str, str] = {}
    for table, targets, label in ((spec.kind_synonyms, kinds, "kind"), (spec.prop_synonyms, props_all, "property")):
        for target, words in table.items():
            if target not in targets:
                err.append(f"synonyms for unknown {label} {target!r}")
            for w in words:
                nsyn += 1
                if not re.fullmatch(r"[a-z][a-z0-9' \-]*", w) or len(w.split()) > 3:
                    err.append(f"synonym {w!r}: lowercase words only, at most 3 words")
                elif w in prot:
                    err.append(f"synonym {w!r} (for {target}) already means something in NLCL - it would change "
                               f"existing behaviour; pick another word")
                elif w in kinds or w in props_all:
                    err.append(f"synonym {w!r} is also a kind/property of this module")
                elif w in seen and seen[w] != target:
                    err.append(f"synonym {w!r} points to both {seen[w]!r} and {target!r}")
                seen.setdefault(w, target)
    if nsyn > MAX_SYNONYMS:
        err.append(f"too many synonyms ({nsyn} > {MAX_SYNONYMS})")
    if len(spec.outputs) > MAX_OUTPUTS:
        err.append("too many outputs")
    for o in spec.outputs:
        path, each, tpl = str(o.get("path", "")), str(o.get("each", "")), str(o.get("template", ""))
        if not safe_relpath(path):
            err.append(f"output path {path!r}: must be relative, without '..', and use only letters, digits and ./_-{{}}")
        if each not in kinds and each not in ("all", "module"):
            err.append(f"output {path!r}: 'each' must be a kind, 'all' or 'module' (got {each!r})")
        if len(tpl) > MAX_TEMPLATE:
            err.append(f"output {path!r}: template larger than {MAX_TEMPLATE} characters")
        for text in (path, tpl):
            for m in PLACEHOLDER_RE.finditer(text):
                if m.group(1) not in ALLOWED_PLACEHOLDERS:
                    err.append(f"output {path!r}: unknown placeholder {m.group(0)}")
                if m.group(1) == "prop" and m.group(2) is None:
                    err.append(f"output {path!r}: {{prop}} needs a property name, e.g. {{prop:pressure}}")
    if len(spec.tests) > MAX_TESTS:
        err.append("too many tests")
    if len(spec.tests) < GATE["min_tests"]:
        warn.append(f"only {len(spec.tests)} test(s): the gate needs at least {GATE['min_tests']} "
                    f"(say: test \"create a {spec.name} {next(iter(spec.kinds), 'kind')} called v1\" expects v1.kind=...)")
    for t in spec.tests:
        for e in t.get("expect", []):
            if not re.fullmatch(r"!?[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*(?:=.+)?)?", e):
                err.append(f"test expectation {e!r}: use name.kind=valve, name.prop=value, name.exists or !name")
    return err, warn


def safe_relpath(p: str) -> bool:
    if not p or len(p) > 120 or not PATH_RE.match(p) or p.startswith(("/", "~")) or "\\" in p or ":" in p.replace("{prop:", ""):
        return False
    parts = re.sub(r"\{[^}]*\}", "x", p).split("/")
    return all(x not in ("", ".", "..") for x in parts)


# ================================================================================================ module
class DataModule(DomainModule):
    """A DomainModule built from a Spec.  Pure data: no user code is ever executed."""
    is_user = True

    def __init__(self, spec: Spec):
        self.spec = spec
        self.name = spec.name
        self.title = spec.title or spec.name.title()
        self.aliases = tuple(spec.aliases)
        self.keywords = tuple(dict.fromkeys([*spec.keywords, *spec.all_kind_names()]))
        self.kinds = {"object": {}, **{k: dict(v) for k, v in spec.kinds.items()}}
        self.suggested_props = tuple(dict.fromkeys(p for pr in spec.kinds.values() for p in pr))
        self.protocols = ("http",)
        self.toolchain = "user module (data only)"

    def generate(self, ctx: BuildContext) -> dict[str, str]:
        files: dict[str, str] = {}
        for o in self.spec.outputs:
            each = o["each"]
            if each == "module":
                files[self._path(o["path"], None, ctx)] = self._render(o["template"], None, ctx)
                continue
            for e in ctx.entities:
                if each in ("all", e.kind):
                    files[self._path(o["path"], e, ctx)] = self._render(o["template"], e, ctx)
        return files

    def _path(self, tpl: str, e, ctx) -> str:
        p = self._render(tpl, e, ctx, as_path=True)
        if not safe_relpath(p) or ".." in p.split("/"):                    # re-checked after substitution
            raise ValueError(f"module {self.name}: unsafe output path {p!r}")
        return p

    def _render(self, tpl: str, e, ctx, as_path: bool = False) -> str:
        def sub(m: re.Match) -> str:
            key, arg = m.group(1), m.group(2)
            if key == "module":
                return self.name
            if key == "project":
                return str(ctx.project)
            if key == "entities":
                return ", ".join(x.name for x in ctx.entities)
            if key == "count":
                return str(len(ctx.entities))
            if e is None:
                return m.group(0)
            if key == "name":
                return str(e.name)
            if key == "ident":
                return e.ident
            if key == "class_name":
                return e.class_name
            if key == "kind":
                return e.kind
            if key == "props_json":
                return json.dumps(e.props, sort_keys=True, ensure_ascii=False)
            if key == "prop":
                v = e.props.get(arg, self.kinds.get(e.kind, {}).get(arg, ""))
                return str(v).lower() if isinstance(v, bool) else str(v)
            return m.group(0)
        out = PLACEHOLDER_RE.sub(sub, tpl)
        return re.sub(r"[^\w./\-]", "_", out) if as_path else out


# ================================================================================================ rewrites
def spec_rewrites(spec: Spec) -> list[tuple[list[str], list[str], int]]:
    rules = []
    for table in (spec.kind_synonyms, spec.prop_synonyms):
        for target, words in table.items():
            for w in words:
                rules.append((w.split(), target.split(), 1))
                if table is spec.kind_synonyms and not w.endswith("s"):
                    rules.append(([w + "s"], [target + "s"], 1))
    return rules


def read_params(work: Path) -> dict:
    p = work / "params.json"
    try:
        return {str(k): float(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}
    except (ValueError, OSError):
        return {}


def read_lexicon_tsv(path: Path) -> list[tuple[list[str], list[str], int]]:
    out = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln and not ln.startswith("#"):
                a, b, *_ = ln.split("\t")
                out.append((a.split(), b.split(), 1))
    return out


@contextmanager
def installed(spec: Spec, extra_rules=(), params: dict | None = None):
    """Temporarily register the module in this process (used for training / the gate)."""
    modreg.load_modules()
    mod = DataModule(spec)
    prev = modreg._REGISTRY.get(spec.name)
    modreg._REGISTRY[spec.name] = mod
    lexicon.USER[spec.name] = [*spec_rewrites(spec), *extra_rules]
    WORDS[spec.name] = module_words(spec)
    if params:
        PARAMS[spec.name] = dict(params)
    try:
        yield mod
    finally:
        lexicon.USER.pop(spec.name, None)
        PARAMS.pop(spec.name, None)
        WORDS.pop(spec.name, None)
        if prev is None:
            modreg._REGISTRY.pop(spec.name, None)
        else:
            modreg._REGISTRY[spec.name] = prev


# ================================================================================================ corpus
CONS, VOW = "bdfgklmnprstvz", "aeiou"


def _names(rnd: random.Random, taboo: set[str]) -> Iterator[str]:
    while True:
        w = "".join(rnd.choice(CONS) + rnd.choice(VOW) for _ in range(rnd.choice((2, 3))))
        if rnd.random() < 0.4:
            w += rnd.choice(CONS)
        if len(w) > 3 and w not in taboo:
            yield w


# phrase templates by family; the index decides the split so TEST uses phrasings training never saw
CREATE_T = ["{v} a {m} {k} called {n}", "{v} a {m} {k} named {n}", "please {v} a {m} {k} called {n}",
            "could you {v} a {m} {k} called {n}", "I want you to {v} a {m} {k} called {n}",
            "{v} a {k} called {n} in {m}", "i need a {m} {k} called {n}, {v} it", "{v} one {m} {k} called {n}"]
CREATE_P_T = ["{v} a {m} {k} called {n} with {p} {x}", "{v} a {m} {k} named {n} with {x} {p}",
              "{v} a {m} {k} called {n} having {p} {x}", "{v} a {m} {k} called {n} that has {p} {x}",
              "please {v} a {m} {k} called {n} with a {p} of {x}", "{v} a {k} called {n} in {m} with {p} {x}"]
SET_T = ["set the {p} of {n} to {x}", "make {n}'s {p} {x}", "{n}'s {p} should be {x}", "change {n}'s {p} to {x}",
         "the {p} of {n} needs to be {x}", "{n}'s {p} must be {x}", "please set {n}'s {p} to {x}",
         "update the {p} of {n} to {x}"]
DEL_T = ["{v} {n}", "please {v} {n}", "{v} the {n}", "{v} {n} now", "could you {v} {n}"]
REN_T = ["{v} {a} to {b}", "{a} should be called {b}", "{a} is now called {b}", "please {v} {a} to {b}",
         "{v} the {a} to {b}"]
CREATE_V = ["create", "make", "add", "build", "spawn", "generate", "set up", "construct", "design"]
DELETE_V = ["delete", "remove", "erase", "eliminate", "get rid of", "throw away", "discard", "scrap"]
RENAME_V = ["rename", "retitle", "relabel"]


def _is_test(i: int, n_templates: int) -> bool:
    """The last ~30% of templates of each family are used only for testing."""
    return i >= max(1, round(n_templates * 0.7))


def corpus(spec: Spec, n: int, seed: int = 1, split: str | None = None) -> Iterator[dict]:
    """Yield up to n unique labelled sentences {text, context, gold, family, split}.  Streaming: 1 000 000 is fine."""
    rnd = random.Random(seed)
    taboo = protected_words(exclude=spec.name) | {spec.name} | spec.all_kind_names()
    names = _names(rnd, taboo)
    kinds = list(spec.kinds)
    seen: set[int] = set()
    emitted = attempts = 0
    families = ["create", "create_p", "set", "delete", "rename"]
    while emitted < n and attempts < n * 20 + 1000:
        attempts += 1
        fam = rnd.choice(families)
        k = rnd.choice(kinds)
        word = rnd.choice([k, *spec.kind_synonyms.get(k, [])])
        props = spec.kinds[k]
        name = next(names)
        if fam == "create":
            tpls = CREATE_T
            ti = rnd.randrange(len(tpls))
            v = rnd.choice(CREATE_V)
            row = dict(text=tpls[ti].format(v=v, m=spec.name, k=word, n=name), context=[],
                       gold=[f"create a {spec.name} {k} called {name}"])
        elif fam == "create_p":
            if not props:
                continue
            tpls = CREATE_P_T
            ti = rnd.randrange(len(tpls))
            p = rnd.choice(list(props))
            pw = rnd.choice([p, *spec.prop_synonyms.get(p, [])])
            x = rnd.choice((1, 2, 5, 10, 25, 40, 50, 75, 100, 200))
            row = dict(text=tpls[ti].format(v=rnd.choice(CREATE_V), m=spec.name, k=word, n=name, p=pw, x=x), context=[],
                       gold=[f"create a {spec.name} {k} called {name} with {p} {x}"])
        elif fam == "set":
            if not props:
                continue
            tpls = SET_T
            ti = rnd.randrange(len(tpls))
            p = rnd.choice(list(props))
            pw = rnd.choice([p, *spec.prop_synonyms.get(p, [])])
            x = rnd.choice((1, 2, 5, 10, 25, 40, 50, 75, 100, 200))
            row = dict(text=tpls[ti].format(p=pw, n=name, x=x), context=[f"create a {spec.name} {k} called {name}"],
                       gold=[f"set the {p} of {name} to {x}"])
        elif fam == "delete":
            tpls = DEL_T
            ti = rnd.randrange(len(tpls))
            row = dict(text=tpls[ti].format(v=rnd.choice(DELETE_V), n=name),
                       context=[f"create a {spec.name} {k} called {name}"], gold=[f"delete {name}"])
        else:
            tpls = REN_T
            ti = rnd.randrange(len(tpls))
            b = next(names)
            row = dict(text=tpls[ti].format(v=rnd.choice(RENAME_V), a=name, b=b),
                       context=[f"create a {spec.name} {k} called {name}"], gold=[f"rename {name} to {b}"])
        sp = "test" if _is_test(ti, len(tpls)) else "train"
        if split and sp != split:
            continue
        h = hash((row["text"], tuple(row["context"])))
        if h in seen:
            continue
        seen.add(h)
        row.update(family=fam, split=sp)
        emitted += 1
        yield row


def tokenize_corpus(spec: Spec, n: int, vocab, out: Path | None = None, seed: int = 1) -> dict:
    """Stream n sentences through the tokenizer; returns counts (sentences, tokens, distinct words, token classes)."""
    words: Counter = Counter()
    classes: Counter = Counter()
    sentences = tokens = 0
    t0 = time.time()
    for row in corpus(spec, n, seed):
        sentences += 1
        for t in vocab.tokenize(row["text"]):
            tokens += 1
            classes[t.tag] += 1
            words[t.text.lower()] += 1
    stats = {"sentences": sentences, "tokens": tokens, "distinct_words": len(words),
             "token_classes": dict(classes), "seconds": round(time.time() - t0, 1)}
    if out:
        out.write_text("# word\tcount\n" + "\n".join(f"{w}\t{c}" for w, c in words.most_common()), encoding="utf-8")
    return stats


# ================================================================================================ training
def _examples(rows: Iterator[dict], prefix: str):
    from .learn import Example
    return [Example(id=f"{prefix}{i}", text=r["text"], split=r["split"] if r["split"] in ("train", "test") else "train",
                    context=r["context"], gold=r["gold"], intent=r["family"]) for i, r in enumerate(rows)]


def selfcheck(spec: Spec, work: Path) -> list[str]:
    """The canonical sentences of every kind must work, otherwise nothing can be trained on them."""
    from .learn import Evaluator
    from .knowledge import Knowledge
    bad = []
    kb = Knowledge(None, modreg.load_modules(), pretrained=True)
    ev = Evaluator(kb, work)
    for k, props in spec.kinds.items():
        s = ev.session(rewrites=[])
        out = "\n".join(s.handle(f"create a {spec.name} {k} called probe_a"))
        e = s.state.resolve("probe_a")
        if e is None or e.kind != k:
            bad.append(f"'create a {spec.name} {k} called probe_a' did not create a {k} (got: {out.strip()[:80]!r})")
            continue
        for p in list(props)[:2]:
            s.handle(f"set the {p} of probe_a to 7")
            if str(s.state.resolve("probe_a").props.get(p)) != "7":
                bad.append(f"'set the {p} of probe_a to 7' did not set {p} on a {k}")
    return bad


def train(spec: Spec, work: Path, *, sentences_per_epoch: int = 2000, dev_sentences: int = 1000, max_epochs: int = 12,
          min_epochs: int = 3, patience: int = 2, early_stop: bool = True, tokenize: int = 1_000_000,
          log=print) -> dict:
    """Tokenize the big corpus, then train in full epochs on fresh training sentences; keep the best epoch."""
    from .knowledge import Knowledge
    from .learn import Evaluator, load_corpus, metrics
    from .learn import train as learn_train
    import tempfile
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: dict = {"epochs": [], "tokenize": None}
    with installed(spec):
        bad = selfcheck(spec, work)
        if bad:
            report["error"] = "canonical sentences do not work: " + "; ".join(bad[:3])
            return report
        kb_tmp = Path(tempfile.mkdtemp(prefix="nlcl_train_"))
        kb = Knowledge(kb_tmp, modreg.load_modules(), pretrained=True)
        if tokenize:
            from .tokens import Vocabulary
            v = Vocabulary()
            v.register_domains(modreg.load_modules())
            report["tokenize"] = tokenize_corpus(spec, tokenize, v, work / "tokens.tsv")
            log(f"  tokenized {report['tokenize']['sentences']:,} sentences -> {report['tokenize']['tokens']:,} tokens, "
                f"{report['tokenize']['distinct_words']:,} distinct words ({report['tokenize']['seconds']}s)")
        dev = _examples(corpus(spec, dev_sentences, seed=9_999, split="test"), "d")
        ev = Evaluator(kb, work)
        base_rules = {(tuple(a), tuple(b)) for a, b, _ in kb.rewrites()}
        base_params = dict(kb.params())
        core_train = [e for e in load_corpus() if e.split == "train"]
        best, best_rules, best_params, stale = -1.0, [], dict(base_params), 0
        for epoch in range(1, max_epochs + 1):
            tr = _examples(corpus(spec, sentences_per_epoch, seed=epoch, split="train"), f"e{epoch}_")
            # the weights are fitted on the module's sentences MIXED with core sentences, so they stay good for both
            mix = random.Random(epoch).sample(core_train, min(len(core_train), max(100, len(tr) // 2)))
            learn_train(kb, tr + mix, log=lambda *a: None, cwd=work)
            res = [ev.run(e, kb.rewrites(), kb.params() or None) for e in dev]
            m = metrics(res)
            acc = m["interpretation_accuracy"]
            report["epochs"].append({"epoch": epoch, "train_sentences": len(tr), "dev_accuracy": acc,
                                     "dev_silent_error": m["silent_error_rate"], "rules": len(kb.rewrites())})
            log(f"  epoch {epoch:>2}: train {len(tr):>5} sentences   held-out accuracy {acc:.3f}   "
                f"silent errors {m['silent_error_rate']:.3f}   rules {len(kb.rewrites())}")
            if acc > best + 0.002:
                best, stale = acc, 0
                best_rules = [(a, b) for a, b, _ in kb.rewrites() if (tuple(a), tuple(b)) not in base_rules]
                best_params = dict(kb.params())
            else:
                stale += 1
                if early_stop and epoch >= min_epochs and stale >= patience:
                    log(f"  stopped: no improvement for {patience} epochs")
                    break
        report["best_dev_accuracy"] = best
        report["learned_rules"] = len(best_rules)
        overlay = {k: round(v, 6) for k, v in best_params.items() if abs(v - base_params.get(k, 0.0)) > 1e-6}
        report["learned_params"] = len(overlay)
        (work / "params.json").write_text(json.dumps(overlay, indent=1, sort_keys=True), encoding="utf-8")
        (work / "lexicon.tsv").write_text("# learned by :module train\n" + "\n".join(
            f"{' '.join(a)}\t{' '.join(b)}\tlearned" for a, b in best_rules), encoding="utf-8")
    report["seconds"] = round(time.time() - t0, 1)
    return report


# ================================================================================================ gate
def _expect_ok(s, expr: str) -> tuple[bool, str]:
    if expr.startswith("!"):
        return (s.state.resolve(expr[1:]) is None, f"{expr[1:]} should not exist")
    m = re.fullmatch(r"([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*)(?:=(.+))?)?", expr)
    name, attr, val = m.group(1), m.group(2), m.group(3)
    e = s.state.resolve(name)
    if e is None:
        return False, f"{name} was not created"
    if attr is None or attr == "exists":
        return True, ""
    if attr in ("kind", "domain"):
        got = getattr(e, attr)
    else:
        got = e.props.get(attr)
    if val is None:
        return got is not None, f"{name}.{attr} is not set"
    ok = str(got).lower() == val.strip().strip('"').lower()
    return ok, f"{name}.{attr} is {got!r}, expected {val}"


def run_user_tests(spec: Spec, work: Path) -> list[str]:
    from .learn import Evaluator
    from .knowledge import Knowledge
    fails = []
    kb = Knowledge(None, modreg.load_modules(), pretrained=True)
    ev = Evaluator(kb, work)
    for i, t in enumerate(spec.tests, 1):
        s = ev.session()
        for c in t.get("context", []):
            s.handle(c)
        s.handle(t["say"])
        for ex in t.get("expect", []):
            ok, why = _expect_ok(s, ex)
            if not ok:
                fails.append(f"test {i} ({t['say']!r}): {why}")
        for ef in t.get("expect_file", []):
            path, _, needle = ef.partition("::")
            s.build()
            f = s.build_dir / spec.name / path
            if not f.exists() or needle not in f.read_text(encoding="utf-8", errors="replace"):
                fails.append(f"test {i}: expected file {path!r} containing {needle!r}")
    return fails


def build_check(spec: Spec, work: Path) -> list[str]:
    """Every kind must build: files are produced, paths are safe, no unfilled placeholders."""
    from .learn import Evaluator
    from .knowledge import Knowledge
    problems = []
    kb = Knowledge(None, modreg.load_modules(), pretrained=True)
    ev = Evaluator(kb, work)
    s = ev.session()
    for i, k in enumerate(spec.kinds):
        s.handle(f"create a {spec.name} {k} called probe_{i}")
    mod = modreg.load_modules()[spec.name]
    ents = [e for e in s.state.entities.values() if e.domain == spec.name]
    ctx = BuildContext(system=s.state, domain=spec.name, entities=ents, channels=[], outdir=work, project="check")
    try:
        files = mod.generate(ctx)
    except Exception as e:                                           # noqa: BLE001
        return [f"build failed: {e}"]
    for o in spec.outputs:
        if o["each"] in spec.kinds and not any(e.kind == o["each"] for e in ents):
            problems.append(f"output {o['path']!r}: no probe entity of kind {o['each']!r}")
    for path, content in files.items():
        if not safe_relpath(path):
            problems.append(f"unsafe output path {path!r}")
        if PLACEHOLDER_RE.search(content):
            problems.append(f"{path}: unfilled placeholder {PLACEHOLDER_RE.search(content).group(0)}")
    if spec.outputs and not files:
        problems.append("the module has output templates but built no file")
    return problems


def gate(spec: Spec, work: Path, *, dev_sentences: int = 1000, log=print) -> dict:
    """The acceptance test, run in the PRODUCTION configuration (pretrained KB + spec synonyms + learned lexicon)."""
    from .knowledge import Knowledge
    from .learn import Evaluator, load_corpus, metrics
    from .learn import evaluate as core_eval
    out: dict = {"checks": {}, "reasons": []}
    learned = read_lexicon_tsv(work / "lexicon.tsv")
    mparams = read_params(work)
    core = load_corpus()
    kb_base = Knowledge(None, {k: v for k, v in modreg.load_modules().items() if not getattr(v, "is_user", False)},
                        pretrained=True)
    base = core_eval(kb_base, core)[0]["interpretation_accuracy"]
    with installed(spec, learned, mparams):
        errs, _ = validate(spec, existing_ok=True)
        out["checks"]["spec_valid"] = not errs
        out["reasons"] += errs
        fails = run_user_tests(spec, work)
        out["checks"]["user_tests"] = {"passed": len(spec.tests) - len({f.split(':')[0] for f in fails}), "total": len(spec.tests)}
        out["reasons"] += fails
        if len(spec.tests) < GATE["min_tests"]:
            out["reasons"].append(f"fewer than {GATE['min_tests']} tests")
        kb = Knowledge(None, modreg.load_modules(), pretrained=True)
        ev = Evaluator(kb, work)
        dev = _examples(corpus(spec, dev_sentences, seed=7_777, split="test"), "g")
        pm = {**kb.params(), **mparams} or None                # what a session uses for sentences about this module
        res = [ev.run(e, kb.rewrites(), pm) for e in dev]
        m = metrics(res)
        again = [ev.run(e, kb.rewrites(), pm) for e in dev[:200]]
        deterministic = [r["summary"] for r in res[:200]] == [r["summary"] for r in again]
        out["checks"]["params"] = {"overlay_keys": len(mparams)}
        out["checks"]["heldout"] = {"sentences": len(dev), "accuracy": m["interpretation_accuracy"],
                                    "silent_error_rate": m["silent_error_rate"]}
        if m["interpretation_accuracy"] < GATE["heldout_accuracy"]:
            out["reasons"].append(f"held-out accuracy {m['interpretation_accuracy']:.3f} < {GATE['heldout_accuracy']}")
        if m["silent_error_rate"] > GATE["silent_error_rate"]:
            out["reasons"].append(f"silent error rate {m['silent_error_rate']:.3f} > {GATE['silent_error_rate']}")
        if not deterministic:
            out["reasons"].append("results are not deterministic")
        after = core_eval(kb, core)[0]["interpretation_accuracy"]
        out["checks"]["core_regression"] = {"before": base, "after": after}
        if after < base - GATE["core_regression"]:
            out["reasons"].append(f"core benchmark dropped {base:.4f} -> {after:.4f} (the module changes how "
                                  f"existing sentences are read)")
        bc = build_check(spec, work)
        out["checks"]["build"] = not bc
        out["reasons"] += bc
    out["passed"] = not out["reasons"]
    return out


# ================================================================================================ storage / registry
def module_path(name: str) -> Path:
    return modules_dir() / name


def load_spec(name: str) -> Spec:
    p = module_path(name) / "module.toml"
    if not p.exists():
        raise SpecError(f"no module {name!r} (looked in {p.parent}); create it with :module new {name}")
    return Spec.from_toml(p.read_text(encoding="utf-8"))


def save_spec(spec: Spec) -> Path:
    d = module_path(spec.name)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "module.toml"
    p.write_text(spec.to_toml(), encoding="utf-8", newline="\n")
    return p


def read_status(name: str) -> dict:
    p = module_path(name) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"status": "draft"}


def write_status(name: str, **kw) -> dict:
    st = {**read_status(name), **kw}
    (module_path(name) / "status.json").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    return st


def current_status(spec: Spec) -> str:
    st = read_status(spec.name)
    if st.get("spec_hash") and st["spec_hash"] != spec.digest() and st.get("status") in ("trained", "passed", "failed"):
        return "stale"                                              # the spec was edited after training / the gate
    return st.get("status", "draft")


def load_enabled() -> list[str]:
    """Register every module that PASSED the gate for exactly its current spec.  Called by modreg.load_modules()."""
    loaded = []
    root = modules_dir()
    if not root.exists():
        return loaded
    for d in sorted(p for p in root.iterdir() if (p / "module.toml").exists()):
        try:
            spec = Spec.from_toml((d / "module.toml").read_text(encoding="utf-8"))
            st = read_status(spec.name)
            if not (st.get("status") == "passed" and st.get("enabled") and st.get("spec_hash") == spec.digest()):
                continue
            errs, _ = validate(spec, existing_ok=True)
            if errs:
                continue
            modreg._REGISTRY[spec.name] = DataModule(spec)
            lexicon.USER[spec.name] = [*spec_rewrites(spec), *read_lexicon_tsv(d / "lexicon.tsv")]
            WORDS[spec.name] = module_words(spec)
            ov = read_params(d)
            if ov:
                PARAMS[spec.name] = ov
            loaded.append(spec.name)
        except Exception:                                           # noqa: BLE001 - a broken module never breaks NLCL
            continue
    return loaded


def activate(name: str) -> None:
    spec = load_spec(name)
    modreg.load_modules()
    modreg._REGISTRY[spec.name] = DataModule(spec)
    lexicon.USER[spec.name] = [*spec_rewrites(spec), *read_lexicon_tsv(module_path(name) / "lexicon.tsv")]
    WORDS[spec.name] = module_words(spec)
    ov = read_params(module_path(name))
    if ov:
        PARAMS[spec.name] = ov


def deactivate(name: str) -> None:
    modreg._REGISTRY.pop(name, None)
    lexicon.USER.pop(name, None)
    PARAMS.pop(name, None)
    WORDS.pop(name, None)


# ================================================================================================ english builder
def _words(s: str) -> list[str]:
    return [w.strip().strip('"\'').lower() for w in re.split(r",|\band\b|\bor\b", s) if w.strip().strip('"\'')]


def _num_or_text(v: str):
    v = v.strip().strip('"')
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d+", v):
        return float(v)
    if v.lower() in ("true", "yes", "on"):
        return True
    if v.lower() in ("false", "no", "off"):
        return False
    return v


def say(spec: Spec, sentence: str) -> str:
    """Apply one English sentence to the spec; returns what changed.  Raises SpecError if not understood."""
    s = sentence.strip().rstrip(".")
    low = s.lower()
    m = re.fullmatch(r"(?:title|call the module)\s*[: ]\s*\"?(.+?)\"?", s, re.I)
    if m and low.startswith(("title", "call the module")):
        spec.title = m.group(1)
        return f"title: {spec.title}"
    m = re.fullmatch(r"(aliases|keywords)\s*[: ]\s*(.+)", s, re.I)
    if m:
        words = _words(m.group(2))
        getattr(spec, m.group(1).lower()).extend(w for w in words if w not in getattr(spec, m.group(1).lower()))
        return f"{m.group(1).lower()}: {', '.join(words)}"
    m = re.fullmatch(r"(?:add |define |there is )?an? kind (?:called |named )?([a-z][\w]*)(?:\s+(?:with|having|that has)(?: the)?(?: properties| props| property)?\s+(.+))?", s, re.I) \
        or re.fullmatch(r"(?:add |define )?(?:a |an )?kind ([a-z][\w]*)(?:\s+(?:with|having|that has)(?: properties| props| property)?\s+(.+))?", s, re.I)
    if m:
        kind = m.group(1).lower()
        props = spec.kinds.setdefault(kind, {})
        names = []
        for part in _words(m.group(2) or ""):
            pm = re.fullmatch(r"([a-z][\w]*)(?:\s*(?:=|of|default)\s*(.+))?", part)
            if pm:
                props.setdefault(pm.group(1), _num_or_text(pm.group(2)) if pm.group(2) else 0)
                names.append(pm.group(1))
        return f"kind {kind}" + (f" with {', '.join(names)}" if names else "")
    m = re.fullmatch(r"(?:property )([a-z][\w]*) is (?:also )?(?:called|known as|another word for)\s+(.+)", s, re.I)
    if m:
        spec.prop_synonyms.setdefault(m.group(1).lower(), []).extend(_words(m.group(2)))
        return f"property {m.group(1).lower()} also called {', '.join(_words(m.group(2)))}"
    m = re.fullmatch(r"([a-z][\w]*) is (?:also )?(?:called|known as)\s+(.+)", s, re.I)
    if m and m.group(1).lower() in spec.kinds:
        spec.kind_synonyms.setdefault(m.group(1).lower(), []).extend(_words(m.group(2)))
        return f"{m.group(1).lower()} also called {', '.join(_words(m.group(2)))}"
    m = re.fullmatch(r"(.+?) (?:is|are) (?:another word|other words|synonyms?|words) for ([a-z][\w]*)", s, re.I)
    if m and m.group(2).lower() in spec.kinds:
        spec.kind_synonyms.setdefault(m.group(2).lower(), []).extend(_words(m.group(1)))
        return f"{', '.join(_words(m.group(1)))} also mean {m.group(2).lower()}"
    m = re.fullmatch(r"for (?:each|every) ([a-z][\w]*|module|entity) write (?:a )?file ([\w./{}:\-]+) (?:with|containing) (?:\"(.*)\"|'(.*)')", s, re.I | re.S)
    if m:
        each = {"entity": "all"}.get(m.group(1).lower(), m.group(1).lower())
        tpl = (m.group(3) if m.group(3) is not None else m.group(4)).replace("\\n", "\n")
        spec.outputs.append({"path": m.group(2), "each": each, "template": tpl})
        return f"output {m.group(2)} for each {each}"
    m = re.fullmatch(r"test\s*[: ]?\s*\"(.+?)\"(?:\s+after\s+((?:\"[^\"]+\"(?:\s*(?:,|and)\s*)?)+))?\s+expects?\s+(.+)", s, re.I)
    if m:
        say_ = m.group(1)
        ctx = re.findall(r'"([^"]+)"', m.group(2) or "")
        exp = [x.strip() for x in re.split(r",\s*", m.group(3)) if x.strip()]
        spec.tests.append({"say": say_, "context": ctx, "expect": exp})
        return f"test: {say_!r}" + (f" after {ctx}" if ctx else "") + f" expects {', '.join(exp)}"
    raise SpecError("I did not understand that. Sentences I know:\n"
                    "   a kind called valve with properties pressure and open\n"
                    "   valve is also called tap, faucet\n"
                    "   property pressure is also called psi\n"
                    "   for each valve write file valves/{ident}.json with \"{props_json}\"\n"
                    "   test \"create a NAME valve called v1 with pressure 5\" expects v1.kind=valve, v1.pressure=5\n"
                    "   test \"set the psi of v1 to 9\" after \"create a NAME valve called v1\" expects v1.pressure=9\n"
                    "   title \"Valve network\"   keywords valve, pipe")
