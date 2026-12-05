"""Autopilot: NLCL improves its own *rules*, on a schedule, sized to the machine it runs on - and can undo it.

What it may change (data only, never Python source):
    rules.tsv          extra word/phrase rewrites it learned           (applied like the lexicon)
    params.json        weight parameters refitted on the same evidence  (global overlay)
    quarantine.tsv     rules it found to cause failures and switched off (also switches off lexicon rows)

One cycle (python -m nlcl.autopilot cycle  /  :auto cycle):

    1 probe     hardware -> a plan sized to the machine (workers, sentences, time budget); a speed
                calibration decides how many sentences fit.  Not idle, low RAM, low disk -> it waits.
    2 measure   baseline: built-in held-out benchmark + a fixed held-out set of word-sentences
    3 convert   words with a known meaning (lexicon, modules, words.tsv) -> labelled sentences, round-robin so
                every word gets its share (a million words are streamed, never held in memory)
    4 debug     rules that make currently failing sentences fail are found by removal and quarantined
    5 learn     failing sentences + a core mix -> candidate rules and candidate weights
    6 gate      candidate must not lower core accuracy, must not raise silent errors, must improve the word set,
                and every enabled user module must still pass its own gate.  If it fails, the rules are
                bisected: culprits are quarantined, the safe subset is kept
    7 commit    atomic, with a backup (:auto rollback undoes it) and a history record

It does not edit its own code *by itself*: a code defect is *diagnosed* (failing
tests, offending rule, last change) into diagnosis.md, and the AGENT layer
(nlcl/agent.py: self_repair) then acts on it autonomously - but only through
the test gate: a patch is applied on a copy first and committed only if the
whole unit suite goes green there, atomically, backed up, and rollback-able.
Words it has no meaning for are listed, never guessed.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

from . import lexicon
from . import modules as modreg

AUTO = "__auto__"
PARAMS: dict = {}                         # active global weight overlay (params.json)
MIN_RAM_MB, MIN_DISK_GB = 600, 1.0
WORKER_MB = 400                           # measured: one evaluation worker (KB + session) stays under this
GATE = {"core_drop": 0.002, "silent_rise": 0.002}


def state_dir() -> Path:
    return Path(os.environ.get("NLCL_AUTO_DIR") or Path.cwd() / "nlcl_auto")


# ===================================================================================== hardware
@dataclass
class Hardware:
    cpus: int
    ram_total_mb: int
    ram_avail_mb: int
    load1: float | None
    disk_free_gb: float
    platform: str


def probe() -> Hardware:
    ram_t = ram_a = 0
    mi = Path("/proc/meminfo")
    try:
        if mi.exists():
            kv = {ln.split(":")[0]: int(ln.split()[1]) for ln in mi.read_text().splitlines() if ":" in ln and len(ln.split()) > 1}
            ram_t, ram_a = kv.get("MemTotal", 0) // 1024, kv.get("MemAvailable", kv.get("MemFree", 0)) // 1024
        elif sys.platform == "darwin":
            import subprocess
            ram_t = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) // 2**20
            ram_a = ram_t // 2
        elif os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                            ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            ms = MS()
            ms.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            ram_t, ram_a = ms.tp // 2**20, ms.ap // 2**20
    except Exception:                                              # noqa: BLE001 - unknown: assume a small machine
        ram_t = ram_a = 2048
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = None
    disk = shutil.disk_usage(Path.cwd()).free / 2**30
    return Hardware(os.cpu_count() or 1, ram_t or 2048, ram_a or 1024, load, round(disk, 1), sys.platform)


@dataclass
class Plan:
    workers: int
    budget_s: int
    rate: float                 # sentences / second / worker, measured
    dev_sentences: int
    train_sentences: int
    idle: bool
    reason: str


def make_plan(hw: Hardware, budget_minutes: float = 20, rate: float = 100.0, force: bool = False) -> Plan:
    """Size a cycle to this machine.  Leaves one core free, ~400 MB per worker, and measured speed decides counts."""
    by_cpu = max(1, hw.cpus - 1) if hw.cpus > 2 else 1
    by_ram = max(1, int((hw.ram_avail_mb - 300) // WORKER_MB))
    workers = max(1, min(by_cpu, by_ram, 16))
    reasons = []
    idle = True
    if hw.load1 is not None and hw.load1 > 0.7 * hw.cpus:
        idle = False
        reasons.append(f"machine busy (load {hw.load1:.2f} on {hw.cpus} cpus)")
    if hw.ram_avail_mb < MIN_RAM_MB:
        idle = False
        reasons.append(f"low memory ({hw.ram_avail_mb} MB free)")
    if hw.disk_free_gb < MIN_DISK_GB:
        idle = False
        reasons.append(f"low disk ({hw.disk_free_gb} GB free)")
    budget = int(budget_minutes * 60)
    tput = rate * workers * 0.85
    dev = int(max(200, min(20_000, tput * budget * 0.12)))
    train = int(max(300, min(200_000, tput * budget * 0.25)))
    if force and not idle:
        pass
    if force:
        idle, reasons = True, reasons + ["forced"]
    return Plan(workers, budget, round(rate, 1), dev, train, idle, "; ".join(reasons) or f"{workers} worker(s), {hw.ram_avail_mb} MB free")


# ===================================================================================== state on disk
def read_tsv(path: Path) -> list[tuple[list[str], list[str]]]:
    out = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln and not ln.startswith("#"):
                a, b, *_ = ln.split("\t")
                out.append((a.split(), b.split()))
    return out


def write_tsv(path: Path, rows: list, header: str, meta: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(f"# {header}\n" + "".join(f"{' '.join(a)}\t{' '.join(b)}\t{meta}\n" for a, b in rows), encoding="utf-8")
    os.replace(tmp, path)                                          # atomic


def load_state() -> dict:
    d = state_dir()
    pj = d / "params.json"
    try:
        params = {str(k): float(v) for k, v in json.loads(pj.read_text()).items()} if pj.exists() else {}
    except (ValueError, OSError):
        params = {}
    return {"rules": read_tsv(d / "rules.tsv"), "quarantine": read_tsv(d / "quarantine.tsv"), "params": params}


def apply_state(rules: list, quarantine: list, params: dict) -> None:
    """Make (rules, quarantine, params) the active configuration of this process."""
    lexicon.QUARANTINE.clear()
    lexicon.QUARANTINE.update(tuple(a) for a, _ in quarantine)
    lexicon.USER[AUTO] = [(list(a), list(b), 1) for a, b in rules if tuple(a) not in lexicon.QUARANTINE]
    PARAMS.clear()
    PARAMS.update(params)


def activate_from_disk() -> None:
    """Called when modules are loaded: what the last committed cycle learned is active in every session."""
    if not (state_dir() / "rules.tsv").exists() and not (state_dir() / "quarantine.tsv").exists() \
            and not (state_dir() / "params.json").exists():
        return
    st = load_state()
    apply_state(st["rules"], st["quarantine"], st["params"])


def overlay(base: dict) -> dict:
    return {**base, **PARAMS} if PARAMS else base


# ===================================================================================== words -> sentences
CONS, VOW = "bdfgklmnprstvz", "aeiou"
PAIRS = [("game", "enemy"), ("game", "coin"), ("game", "bullet"), ("python", "service"), ("hardware", "led")]
PLAYER_PROPS = {"health", "speed", "damage", "score", "lives"}
ADJ_PROP = {"fast": "speed", "slow": "speed"}
CREATE_T = ["{w} a {d} {k} called {n}", "{w} a {d} {k} named {n}", "please {w} a {d} {k} called {n}", "could you {w} a {d} {k} called {n}"]
DELETE_T = ["{w} {n}", "please {w} {n}", "{w} the {n}", "could you {w} {n}"]
RENAME_T = ["{w} {a} to {b}", "please {w} {a} to {b}", "{w} the {a} to {b}"]
KIND_T = ["create a {d} {w} called {n}", "make a {d} {w} named {n}", "please add a {d} {w} called {n}"]
PROP_T = ["set the {w} of {n} to {x}", "make {n}'s {w} {x}", "please change the {w} of {n} to {x}", "{n}'s {w} should be {x}"]
ADJ_T = ["make {n} {w}", "{n} should be {w}", "please make {n} {w}"]


@dataclass(frozen=True)
class Word:
    word: str
    cls: str        # verb | kind | prop | adj
    target: str     # create | delete | rename | <kind> | <property> | <adjective>


def builtin_inventory() -> list[Word]:
    """Every word the lexicon / modules claim to understand: monitoring them detects regressions."""
    out: list[Word] = []
    d = lexicon.DIR
    for cls in ("verb", "kind", "prop", "adj"):
        f = d / f"{cls}.tsv"
        if f.exists():
            for ln in f.read_text(encoding="utf-8").splitlines():
                if ln and not ln.startswith("#"):
                    a, b, *_ = ln.split("\t")
                    if " " not in a and " " not in b and cls != "verb" or cls == "verb" and b in ("create", "delete", "rename") and " " not in b:
                        out.append(Word(a, cls, b))
    return out


def read_words(path: Path) -> list[Word]:
    """words.tsv: `word<TAB>class<TAB>target` - new words with the meaning they should have (to be proven by the gate)."""
    out = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln and not ln.startswith("#"):
                p = ln.split("\t")
                if len(p) >= 3 and p[1] in ("verb", "kind", "prop", "adj"):
                    out.append(Word(p[0].strip().lower(), p[1], p[2].strip().lower()))
    return out


def inventory() -> list[Word]:
    seen, out = set(), []
    for w in [*builtin_inventory(), *read_words(state_dir() / "words.tsv")]:
        if (w.word, w.cls, w.target) not in seen:
            seen.add((w.word, w.cls, w.target))
            out.append(w)
    return out


def _names(rnd: random.Random) -> Iterator[str]:
    taboo = {" ".join(a) for a, _, _ in lexicon.load()}
    while True:
        w = "".join(rnd.choice(CONS) + rnd.choice(VOW) for _ in range(rnd.choice((2, 3))))
        if rnd.random() < 0.4:
            w += rnd.choice(CONS)
        if len(w) > 3 and w not in taboo:
            yield w


def _kind_domain(kind: str) -> str | None:
    for m in modreg.load_modules().values():
        if kind in m.kinds and kind != "object":
            return m.name
    return None


def sentences(words: Iterable[Word], n: int, seed: int = 1) -> Iterator[dict]:
    """Round-robin over the words: every word gets its share of n sentences.  Streams; nothing is held in memory.
    Rows: {word, cls, text, context, gold}.  Words without a sentence frame are skipped (see coverage())."""
    rnd = random.Random(seed)
    names = _names(rnd)
    ws = list(words)
    rnd.shuffle(ws)
    if not ws:
        return
    emitted = i = 0
    while emitted < n and i < n * 4 + len(ws):
        w = ws[i % len(ws)]
        i += 1
        row = _frame(w, rnd, names)
        if row:
            row.update(word=w.word, cls=w.cls)
            emitted += 1
            yield row


_CANON_OK: dict = {}


def canonical_ok(key: tuple, text: str, context: list, gold: list) -> bool:
    """Does the canonical (known-good) sentence of this frame work?  If not, failures of paraphrases prove nothing."""
    if key not in _CANON_OK:
        res = score([dict(text=text, context=context, gold=gold, split="test")], 1, *_cfg())
        _CANON_OK[key] = bool(res and res[0]["right"])
    return _CANON_OK[key]


def _cfg():
    """Frames are validated against the CLEAN configuration (built-in lexicon only: no autopilot rules, nothing
    quarantined, default weights).  Validating against the current configuration would hide the very regressions
    that configuration causes."""
    return [], [], {}


def _frame(w: Word, rnd: random.Random, names) -> dict | None:
    row = _frame0(w, rnd, names)
    if not row:
        return None
    canon = {"verb": f"{w.target}", "kind": w.target, "prop": w.target, "adj": w.target}[w.cls]
    key = (w.cls, w.target, row["gold"][0].split(" called ")[0] if w.cls in ("verb", "kind") and w.target == "create" else "")
    n = row["gold"][0]
    if not canonical_ok(key, n, row["context"], row["gold"]):
        return None
    return row


def _frame0(w: Word, rnd: random.Random, names) -> dict | None:
    n = next(names)
    x = rnd.choice((2, 5, 10, 25, 40, 50, 75, 100))
    if w.cls == "verb" and w.target == "create":
        d, k = rnd.choice(PAIRS)
        return dict(text=rnd.choice(CREATE_T).format(w=w.word, d=d, k=k, n=n), context=[], gold=[f"create a {d} {k} called {n}"])
    if w.cls == "verb" and w.target == "delete":
        return dict(text=rnd.choice(DELETE_T).format(w=w.word, n=n), context=[f"create a game player called {n}"], gold=[f"delete {n}"])
    if w.cls == "verb" and w.target == "rename":
        b = next(names)
        return dict(text=rnd.choice(RENAME_T).format(w=w.word, a=n, b=b), context=[f"create a game player called {n}"], gold=[f"rename {n} to {b}"])
    if w.cls == "kind":
        d = _kind_domain(w.target)
        if d:
            return dict(text=rnd.choice(KIND_T).format(w=w.word, d=d, n=n), context=[], gold=[f"create a {d} {w.target} called {n}"])
    if w.cls == "prop" and w.target in PLAYER_PROPS:
        return dict(text=rnd.choice(PROP_T).format(w=w.word, n=n, x=x), context=[f"create a game player called {n}"],
                    gold=[f"set the {w.target} of {n} to {x}"])
    if w.cls == "adj" and w.target in ADJ_PROP:
        return dict(text=rnd.choice(ADJ_T).format(w=w.word, n=n), context=[f"create a game player called {n} with speed 10"],
                    gold=[f"make {n} {w.target}"])
    return None


def coverage(words: list[Word]) -> dict:
    """How many words can be turned into labelled sentences; the rest need a human (or a new frame)."""
    rnd = random.Random(0)
    names = _names(rnd)
    ok = [w for w in words if _frame(w, rnd, names)]
    return {"words": len(words), "with_sentences": len(ok), "without": [w.word for w in words if w not in set(ok)][:50]}


# ===================================================================================== scoring (parallel)
_EV = None


class _CleanGold:
    """Mixin for learn.Evaluator: the labels (gold sentences and their context) are ALWAYS read with the clean
    configuration - built-in lexicon only, no autopilot rule, nothing quarantined, default weights.  If the labels were
    read with the configuration under test, a rule that changes what 'enemy' means would change the label too and
    the damage would be invisible."""

    def _clean(self):
        from contextlib import contextmanager

        @contextmanager
        def cm():
            saved = (lexicon.USER.get(AUTO), set(lexicon.QUARANTINE), dict(PARAMS))
            lexicon.USER[AUTO] = []
            lexicon.QUARANTINE.clear()
            PARAMS.clear()
            try:
                yield
            finally:
                if saved[0] is None:
                    lexicon.USER.pop(AUTO, None)
                else:
                    lexicon.USER[AUTO] = saved[0]
                lexicon.QUARANTINE.update(saved[1])
                PARAMS.update(saved[2])
        return cm()

    def context_state(self, ctx):
        with self._clean():
            return super().context_state(ctx)

    def gold_signature(self, ex):
        with self._clean():
            return super().gold_signature(ex)


def _init_worker(rules, quarantine, params):
    global _EV
    from .knowledge import Knowledge
    from .learn import Evaluator

    class Ev(_CleanGold, Evaluator):
        pass
    mods = modreg.load_modules()                                   # first: loading re-reads the state on disk ...
    apply_state(rules, quarantine, params)                         # ... which must not override the one under test
    kb = Knowledge(None, mods, pretrained=True)
    _EV = (Ev(kb, Path(tempfile.mkdtemp(prefix="nlcl_ap_"))), kb)


def _score_chunk(rows: list[dict]) -> list[dict]:
    from .learn import Example
    ev, kb = _EV
    out = []
    for r in rows:
        ex = Example(id="x", text=r["text"], split=r.get("split", "test"), context=r.get("context", []), gold=r.get("gold", []),
                     valid=r.get("valid", True))
        res = ev.run(ex, kb.rewrites(), overlay(kb.params()) or None)
        out.append({"right": res["right"], "weight": res["weight"], "executed": res["executed"], "word": r.get("word"),
                    "cls": r.get("cls"), "text": r["text"], "summary": res["summary"]})
    return out


def score(rows: list[dict], workers: int, rules, quarantine, params) -> list[dict]:
    """Interpret every row under the given configuration, in `workers` processes."""
    if not rows:
        return []
    if workers <= 1 or len(rows) < 200:
        _init_worker(rules, quarantine, params)
        return _score_chunk(rows)
    size = max(50, len(rows) // (workers * 4))
    chunks = [rows[i:i + size] for i in range(0, len(rows), size)]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(rules, quarantine, params)) as pool:
        return [r for part in pool.map(_score_chunk, chunks) for r in part]


def summarize(res: list[dict]) -> dict:
    n = len(res)
    right = sum(1 for r in res if r["right"])
    silent = sum(1 for r in res if r["executed"] and not r["right"])
    return {"n": n, "accuracy": right / n if n else 0.0, "silent_error_rate": silent / n if n else 0.0}


def calibrate(sample: int = 60) -> float:
    """Measured speed (sentences/second/worker) on THIS machine, right now."""
    rows = [dict(r, split="test") for r in sentences(inventory() or [Word("make", "verb", "create")], sample, seed=3)]
    if not rows:
        return 100.0
    t = time.perf_counter()
    score(rows, 1, [], [], {})
    return round(len(rows) / max(1e-6, time.perf_counter() - t), 1)


def core_rows(split: str = "train") -> list[dict]:
    """Development rows for the autopilot's baselines and gates.

    The autopilot must optimize on DEVELOPMENT data only: training paraphrases
    (split='train', the default). split='test' is refused on purpose - the test
    split is the lockbox that `python -m nlcl.bench` reports on (bench/lockbox.txt
    pins its digest); gating the autopilot on it would turn the reported number
    into a training score (it would go up without any real improvement).
    """
    if split == "test":
        raise ValueError("core_rows('test') refused: the reported benchmark split is a lockbox "
                         "(bench/lockbox.txt). The autopilot gates on development data, never on it.")
    from .learn import load_corpus
    return [dict(text=e.text, context=list(e.context), gold=list(e.gold), valid=e.valid, split=e.split, word="core", cls="core")
            for e in load_corpus() if e.split == split]


# ===================================================================================== self-debugging of rules
def blame(row: dict, rules: list, quarantine: list, params: dict, ready: bool = False) -> list[tuple[list[str], list[str]]]:
    """Which rule makes this sentence fail?  Remove each rule that could fire (its words are in the sentence);
    those whose removal makes the sentence right are the culprits.  Covers learned rules and lexicon rows."""
    if not ready or _EV is None:                                   # the configuration must be in place BEFORE listing rules
        _init_worker(rules, quarantine, params)
    words = re.findall(r"[a-z0-9_']+", row["text"].lower())
    text = " " + " ".join(words) + " "
    cand = []
    for a, b, _ in lexicon.rewrites():
        if " " + " ".join(a) + " " in text and a != b:
            cand.append((list(a), list(b)))
    culprits = []
    for a, b in cand:
        key = tuple(a)
        had = key in lexicon.QUARANTINE
        lexicon.QUARANTINE.add(key)                                # switch the rule off in this process only
        try:
            res = _score_chunk([row])
        finally:
            if not had:
                lexicon.QUARANTINE.discard(key)
        if res and res[0]["right"]:
            culprits.append((a, b))
    return culprits


# ===================================================================================== cycle
def _gate_numbers(workers, rules, quarantine, params, dev_rows, core) -> dict:
    c = summarize(score(core, workers, rules, quarantine, params))
    d = summarize(score(dev_rows, workers, rules, quarantine, params))
    return {"core": c, "dev": d}


def _modules_still_pass(rules, quarantine, params) -> list[str]:
    """Every ENABLED user module must still pass its own gate under the candidate configuration."""
    from . import usermod as um
    bad = []
    apply_state(rules, quarantine, params)
    for name in sorted(n for n in lexicon.USER if n != AUTO and n in modreg._REGISTRY and getattr(modreg._REGISTRY[n], "is_user", False)):
        try:
            res = um.gate(um.load_spec(name), um.module_path(name), dev_sentences=200, log=lambda *a: None)
            if not res["passed"]:
                bad.append(name)
        except Exception:                                          # noqa: BLE001
            bad.append(name)
    return bad


def safe_subset(rules: list, ok, deadline: float) -> tuple[list, list]:
    """Largest subset of `rules` that passes `ok`; the rules that fail on their own are the culprits."""
    if not rules:
        return [], []
    if ok(rules):
        return list(rules), []
    if len(rules) == 1 or time.time() > deadline:
        return [], list(rules) if len(rules) == 1 else []
    mid = len(rules) // 2
    a, ba = safe_subset(rules[:mid], ok, deadline)
    b, bb = safe_subset(rules[mid:], ok, deadline)
    keep = a + b
    if keep and not ok(keep):                                      # the halves interact: keep the larger one only
        keep = max((a, b), key=len)
    return keep, ba + bb


def run_cycle(budget_minutes: float = 20, force: bool = False, words: list[Word] | None = None, log=print,
              seed: int | None = None, check_modules: bool = True, plan_override: dict | None = None) -> dict:
    t0 = time.time()
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    hw = probe()
    rate = calibrate()
    plan = make_plan(hw, budget_minutes, rate, force)
    if plan_override:
        plan = Plan(**{**asdict(plan), **plan_override})
    log(f"hardware: {hw.cpus} cpu, {hw.ram_avail_mb}/{hw.ram_total_mb} MB free, load {hw.load1}, disk {hw.disk_free_gb} GB")
    log(f"plan: {plan.workers} worker(s), measured {plan.rate} sentences/s/worker, {plan.dev_sentences} dev + "
        f"{plan.train_sentences} training sentences, budget {plan.budget_s}s ({plan.reason})")
    if not plan.idle:
        log("not running now: " + plan.reason)
        return {"ran": False, "reason": plan.reason, "plan": asdict(plan)}
    deadline = t0 + plan.budget_s
    st = load_state()
    rules, quarantine, params = st["rules"], st["quarantine"], st["params"]
    words = list(words) if words is not None else inventory()
    _init_worker(rules, quarantine, params)                    # the configuration frames are validated against
    cov = coverage(words)
    hist = d / "history.jsonl"
    cycle = (len(hist.read_text().splitlines()) if hist.exists() else 0) + 1
    seed = seed if seed is not None else 1000 + cycle
    core = core_rows("train")        # dev rows (train paraphrases) - the test split is locked away
    dev = [dict(r, split="test") for r in sentences(words, plan.dev_sentences, seed=7)]
    # 2 measure
    base = _gate_numbers(plan.workers, rules, quarantine, params, dev, core)
    log(f"baseline: dev-core (train paraphrases, NOT the locked test split) {base['core']['accuracy']:.4f} "
        f"(silent {base['core']['silent_error_rate']:.4f})   "
        f"words {base['dev']['accuracy']:.4f} on {base['dev']['n']} sentences")
    # 3 convert words to training sentences and find the failures
    train_rows = [dict(r, split="train") for r in sentences(words, plan.train_sentences, seed=seed)]
    res = score(train_rows, plan.workers, rules, quarantine, params)
    failing = [dict(r, **x) for r, x in zip(train_rows, res) if not x["right"]]
    by_word = Counter(x["word"] for x in failing)
    log(f"converted {len(train_rows)} sentences from {cov['with_sentences']}/{cov['words']} words: {len(failing)} fail "
        f"({len(by_word)} distinct words)")
    # 4 self-debug: rules that cause failures are switched off (if the gate agrees)
    newly_q: list = []
    for r in failing[:60]:
        if time.time() > deadline - plan.budget_s * 0.4:
            break
        for c in blame(r, rules, quarantine + newly_q, params, ready=True):
            if c not in newly_q and c not in quarantine:
                newly_q.append(c)
    if newly_q:
        g = _gate_numbers(plan.workers, rules, quarantine + newly_q, params, dev, core)
        if g["core"]["accuracy"] >= base["core"]["accuracy"] - GATE["core_drop"] and g["dev"]["accuracy"] >= base["dev"]["accuracy"]:
            quarantine = quarantine + newly_q
            base = g
            res = score(train_rows, plan.workers, rules, quarantine, params)          # failures under the repaired setup
            failing = [dict(r, **x) for r, x in zip(train_rows, res) if not x["right"]]
            by_word = Counter(x["word"] for x in failing)
            log(f"self-debug: {len(newly_q)} rule(s) caused failures and were switched off: "
                + ", ".join(f"'{' '.join(a)}'->'{' '.join(b)}'" for a, b in newly_q[:8]))
        else:
            newly_q = []
            log("self-debug: removing the suspected rules did not pass the gate; kept them")
    # 5 learn: candidate rules from the failing word sentences (+ core mix so the weights stay good for both)
    cand_rules, cand_params = [], dict(params)
    val = failing[::2]                       # failing sentences kept for VALIDATION: unseen by the learner
    still = failing[1::2] or failing
    base_p: dict = {}
    if still and time.time() < deadline:
        from .knowledge import Knowledge
        from .learn import Example, load_corpus
        from .learn import train as learn_train
        apply_state(rules, quarantine, params)
        kb = Knowledge(Path(tempfile.mkdtemp(prefix="nlcl_cand_")), modreg.load_modules(), pretrained=True)
        base_set = {(tuple(a), tuple(b)) for a, b, _ in kb.rewrites()}
        base_p = dict(kb.params())
        exs = [Example(id=f"a{i}", text=r["text"], split="train", context=r["context"], gold=r["gold"]) for i, r in enumerate(still[:3000])]
        mix = random.Random(seed).sample([e for e in load_corpus() if e.split == "train"], 120)
        learn_train(kb, exs + mix, log=lambda *a: None, cwd=Path(tempfile.mkdtemp()))
        have = {tuple(a) for a, _ in rules} | {tuple(a) for a, _ in quarantine}
        cand_rules = [(list(a), list(b)) for a, b, _ in kb.rewrites()
                      if (tuple(a), tuple(b)) not in base_set and tuple(a) not in have]
        cand_params = {**params, **{k: round(v, 6) for k, v in kb.params().items() if abs(v - base_p.get(k, 0.0)) > 1e-6}}
    # the inventory already says what each failing word SHOULD mean: propose that rule directly (precise), and keep
    # only those induced rules that involve a failing word (the rest is noise picked up from the core mix)
    intended = {(w.word, w.cls): w.target for w in words}
    apply_state(rules, quarantine, params)
    active_from = {tuple(a) for a, _, _ in lexicon.rewrites()}               # a word that already has a rule is not re-proposed
    direct = []
    for (wd, cls), _n in Counter((r["word"], r["cls"]) for r in failing).items():
        tgt = intended.get((wd, cls))
        if tgt and wd != tgt and " " not in tgt and tuple(wd.split()) not in active_from:
            direct.append((wd.split(), tgt.split()))
    dfrom = {tuple(a) for a, _ in direct}
    fw = {t for r in failing for t in str(r["word"]).split()}
    cand_rules = direct + [(a, b) for a, b in cand_rules if tuple(a) not in dfrom and fw & set(a)]
    # grammar gate (the author's rule): learning may only teach a word a CANONICAL meaning
    # (word -> canonical word inside a grammar class). Rules whose target is a phrase or
    # an unknown word are refused before the gate: those are sentence-shaped patches, the
    # over-fitting path the grammar layer closes (see nlcl/grammar.py, docs/GRAMMAR.md).
    from . import grammar as _grammar
    if cand_rules:
        cand_rules, refused_rules = _grammar.constrain(cand_rules)
        if refused_rules:
            log(f"grammar gate: refused {len(refused_rules)} candidate rule(s) whose target is not a "
                "canonical word (learning extends the vocabulary, never the grammar): "
                + ", ".join(f"'{' '.join(a)}'->'{' '.join(b)}'" for a, b in refused_rules[:8]))
    log(f"learned {len(cand_rules)} candidate rule(s): " + ", ".join(f"'{' '.join(a)}'->'{' '.join(b)}'" for a, b in cand_rules[:8]))
    # 6 gate with bisection
    why: dict = {}

    def ok(subset: list) -> bool:
        key = tuple(" ".join(a) + "->" + " ".join(b) for a, b in subset)
        if val:                                                    # must fix sentences the learner never saw
            vr = score([dict(r, split="test") for r in val], plan.workers, rules + subset, quarantine, params)
            fixed = sum(1 for x in vr if x["right"])
            if not fixed:
                why[key] = "fixed none of the validation sentences it was not trained on"
                return False
        g = _gate_numbers(plan.workers, rules + subset, quarantine, params, dev, core)
        if g["core"]["accuracy"] < base["core"]["accuracy"] - GATE["core_drop"]:
            why[key] = f"core accuracy {base['core']['accuracy']:.4f} -> {g['core']['accuracy']:.4f}"
            return False
        if g["core"]["silent_error_rate"] > base["core"]["silent_error_rate"] + GATE["silent_rise"]:
            why[key] = f"core silent errors {base['core']['silent_error_rate']:.4f} -> {g['core']['silent_error_rate']:.4f}"
            return False
        if g["dev"]["accuracy"] < base["dev"]["accuracy"]:
            why[key] = f"word-set accuracy {base['dev']['accuracy']:.4f} -> {g['dev']['accuracy']:.4f}"
            return False
        if check_modules and _modules_still_pass(rules + subset, quarantine, params):
            why[key] = "an enabled user module no longer passes its gate"
            return False
        return True

    accepted, culprits = safe_subset(cand_rules, ok, deadline)

    def total_right(rs: list) -> int:
        g = _gate_numbers(plan.workers, rules + rs, quarantine, params, dev, core)
        vr = score([dict(r, split="test") for r in val], plan.workers, rules + rs, quarantine, params) if val else []
        return round(g["core"]["accuracy"] * g["core"]["n"]) + round(g["dev"]["accuracy"] * g["dev"]["n"]) + sum(1 for x in vr if x["right"])
    if len(accepted) > 1 and time.time() < deadline:               # a rule that proves nothing does not stay
        best_total = total_right(accepted)
        for r in list(accepted):
            if time.time() > deadline:
                break
            trial = [x for x in accepted if x != r]
            t = total_right(trial)
            if t >= best_total:
                accepted, best_total = trial, t
                log(f"pruned (proved nothing): '{' '.join(r[0])}'->'{' '.join(r[1])}'")
    final = _gate_numbers(plan.workers, rules + accepted, quarantine, params, dev, core)
    new_params, params_used = params, False
    overlay_new = {k: v for k, v in cand_params.items() if abs(v - params.get(k, base_p.get(k, v))) > 1e-6}
    if accepted and overlay_new and time.time() < deadline:
        g2 = _gate_numbers(plan.workers, rules + accepted, quarantine, cand_params, dev, core)
        if g2["core"]["accuracy"] >= final["core"]["accuracy"] and g2["core"]["silent_error_rate"] <= final["core"]["silent_error_rate"] \
                and g2["dev"]["accuracy"] > final["dev"]["accuracy"]:
            new_params, params_used, final = cand_params, True, g2
    # 7 commit (backup first), only if something improved or was debugged
    changed = bool(accepted or newly_q)
    rec = {"cycle": cycle, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": asdict(plan),
           "coverage": {k: v for k, v in cov.items() if k != "without"}, "unlabeled_words": cov["without"][:20],
           "baseline": base, "final": final, "candidates": len(cand_rules), "accepted": len(accepted),
           "rejected_culprits": [[" ".join(a), " ".join(b)] for a, b in culprits],
           "rejected_reasons": {k[0] if len(k) == 1 else "+".join(k): v for k, v in why.items() if len(k) == 1}, "switched_off": [[" ".join(a), " ".join(b)] for a, b in newly_q],
           "failing_words": by_word.most_common(10), "params_updated": params_used, "seconds": round(time.time() - t0, 1), "committed": changed}
    if changed:
        bk = d / "backups" / f"{cycle:04d}"
        bk.mkdir(parents=True, exist_ok=True)
        for f in ("rules.tsv", "quarantine.tsv", "params.json"):
            if (d / f).exists():
                shutil.copy2(d / f, bk / f)
        off = {tuple(a) for a, _ in quarantine + culprits}
        write_tsv(d / "rules.tsv", [r for r in rules + accepted if tuple(r[0]) not in off],
                  "rules learned by the autopilot (python -m nlcl.autopilot status)", f"auto\tcycle{cycle}")
        write_tsv(d / "quarantine.tsv", quarantine + culprits, "rules switched off because they caused failures", f"auto\tcycle{cycle}")
        if params_used:
            (d / "params.json").write_text(json.dumps(new_params, indent=1, sort_keys=True), encoding="utf-8")
        apply_state([r for r in rules + accepted if tuple(r[0]) not in off], quarantine + culprits, new_params)
        log(f"committed: +{len(accepted)} rule(s), {len(newly_q) + len(culprits)} switched off; "
            f"core {base['core']['accuracy']:.4f}->{final['core']['accuracy']:.4f}  words {base['dev']['accuracy']:.4f}->{final['dev']['accuracy']:.4f}")
    else:
        apply_state(rules, quarantine, params)
        log("nothing to commit")
    with open(d / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rec["ran"] = True
    return rec


def rollback(steps: int = 1) -> str:
    d = state_dir()
    bk = sorted((d / "backups").glob("*")) if (d / "backups").exists() else []
    if not bk:
        return "nothing to roll back"
    target = bk[-1]
    for f in ("rules.tsv", "quarantine.tsv", "params.json"):
        if (target / f).exists():
            shutil.copy2(target / f, d / f)
        elif (d / f).exists():
            (d / f).unlink()
    shutil.rmtree(target)
    st = load_state()
    apply_state(st["rules"], st["quarantine"], st["params"])
    return f"restored the state before cycle {int(target.name)}"


def bench_words(n: int = 20000, log=print, workers: int | None = None) -> dict:
    """Do the words NLCL knows still execute exactly as meant?  n sentences, streamed, scored in parallel."""
    hw = probe()
    plan = make_plan(hw, 20, calibrate(), force=True)
    workers = workers or plan.workers
    st = load_state()
    apply_state(st["rules"], st["quarantine"], st["params"])
    words = inventory()
    _init_worker(st["rules"], st["quarantine"], st["params"])
    cov = coverage(words)
    t = time.time()
    rows, res = [], []
    for chunk in _chunks(sentences(words, n, seed=99), 4000):
        rows = [dict(r, split="test") for r in chunk]
        res += score(rows, workers, st["rules"], st["quarantine"], st["params"])
    dt = time.time() - t
    s = summarize(res)
    by_cls = defaultdict(lambda: [0, 0])
    bad_words = Counter()
    for r in res:
        by_cls[r["cls"]][0] += 1
        by_cls[r["cls"]][1] += 1 if r["right"] else 0
        if not r["right"]:
            bad_words[r["word"]] += 1
    out = {"sentences": s["n"], "accuracy": s["accuracy"], "silent_error_rate": s["silent_error_rate"],
           "seconds": round(dt, 1), "per_second": round(s["n"] / max(dt, 1e-6), 1), "workers": workers,
           "words": cov["words"], "words_with_sentences": cov["with_sentences"],
           "by_class": {k: {"n": v[0], "accuracy": round(v[1] / v[0], 4)} for k, v in by_cls.items()},
           "worst_words": bad_words.most_common(10)}
    log(f"{s['n']} sentences from {cov['with_sentences']}/{cov['words']} words in {dt:.0f}s ({out['per_second']}/s, {workers} worker(s)): "
        f"accuracy {s['accuracy']:.4f}, silent errors {s['silent_error_rate']:.4f}")
    return out


def _chunks(it: Iterator, size: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


# ===================================================================================== diagnosis + gated self-repair
def diagnose(run_tests: bool = True, log=print) -> str:
    """Write diagnosis.md: failing tests, the rules involved, recent change.

    The agent then acts on it itself: ':auto selfrepair' applies candidate patches
    on a copy of the tree and commits only what makes the suite green (atomic,
    backed up, rollback-able with ':auto rollback code')."""
    import subprocess
    lines = ["# Autopilot diagnosis", f"_{time.strftime('%Y-%m-%d %H:%M:%S')}_", ""]
    if run_tests:
        root = Path(__file__).resolve().parent.parent
        tests = root / "tests"
        if tests.exists():
            p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(tests)], cwd=root, capture_output=True,
                               text=True, timeout=1800)
            fails = re.findall(r"^(?:FAIL|ERROR): (\S+) \(([^)]+)\)", p.stderr, re.M)
            lines += [f"## Unit tests: {'all passed' if p.returncode == 0 else str(len(fails)) + ' failing'}", ""]
            for name, where in fails[:30]:
                lines.append(f"- `{where}`")
            if p.returncode != 0:
                lines += ["", "```", p.stderr[-3000:], "```", ""]
    hist = state_dir() / "history.jsonl"
    if hist.exists():
        last = json.loads(hist.read_text(encoding="utf-8").splitlines()[-1])
        lines += ["## Last cycle", f"core {last['baseline']['core']['accuracy']:.4f} -> {last['final']['core']['accuracy']:.4f}, "
                  f"accepted {last['accepted']}, switched off {len(last['switched_off']) + len(last['rejected_culprits'])}", ""]
        if last["rejected_culprits"] or last["switched_off"]:
            lines.append("Rules that caused failures: " + ", ".join(f"`{a}` -> `{b}`" for a, b in last["switched_off"] + last["rejected_culprits"]))
        if last["unlabeled_words"]:
            lines.append("Words without a sentence frame (need a human): " + ", ".join(last["unlabeled_words"]))
    lines += ["", "Code IS changed by the agent now - but only through the test-gated pipeline: run `:auto selfrepair`",
             "to apply candidate patches on a copy first; a patch is committed only if the unit tests go green there",
             "(atomic, backed up to nlcl_auto/code_backups, rollback with `:auto rollback code`).",
             "The `:fix <file>: <what is wrong>` flow (now auto-approving) remains for code the developer points at."]
    path = state_dir() / "diagnosis.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


# ===================================================================================== schedule
def schedule_commands(every_hours: float = 24, minutes: float = 20) -> dict[str, str]:
    """The command that runs a cycle on a schedule, for each OS.  Printed, never installed: a person confirms."""
    py = sys.executable
    cwd = str(Path.cwd())
    run = f'"{py}" -m nlcl.autopilot cycle --minutes {minutes:g}'
    hrs = max(1, int(every_hours))
    return {
        "linux (cron)": f"(crontab -l 2>/dev/null; echo '0 */{hrs} * * * cd {cwd} && {run} >> nlcl_auto/cron.log 2>&1') | crontab -",
        "linux (systemd timer)": f"# ~/.config/systemd/user/nlcl-auto.service: ExecStart={run} (WorkingDirectory={cwd})\n"
                                 f"# ~/.config/systemd/user/nlcl-auto.timer:   OnUnitActiveSec={hrs}h   then: systemctl --user enable --now nlcl-auto.timer",
        "macOS (launchd)": f"# ~/Library/LaunchAgents/io.nlcl.auto.plist: ProgramArguments {run}, WorkingDirectory {cwd}, StartInterval {hrs * 3600}\n"
                           f"# then: launchctl load ~/Library/LaunchAgents/io.nlcl.auto.plist",
        "windows (Task Scheduler)": f'schtasks /Create /SC HOURLY /MO {hrs} /TN "NLCL autopilot" /TR "cmd /c cd /d {cwd} && \\"{py}\\" -m nlcl.autopilot cycle --minutes {minutes:g}"',
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m nlcl.autopilot", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["cycle", "daemon", "bench", "status", "rollback", "diagnose", "plan", "schedule",
                                     "agent", "selfrepair"])
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--every-hours", type=float, default=24)
    ap.add_argument("--words", type=int, default=20000, help="sentences for `bench`")
    ap.add_argument("--force", action="store_true", help="ignore the idle check")
    a = ap.parse_args(argv)
    if a.cmd == "agent":
        from .agent import cycle as agent_cycle
        return agent_cycle(a.minutes, a.force) or 0
    if a.cmd == "selfrepair":
        from .agent import self_repair
        rec = self_repair()
        print(f"self-repair: {rec}")
        return 0
    if a.cmd == "cycle":
        run_cycle(a.minutes, a.force)
    elif a.cmd == "daemon":
        while True:
            try:
                run_cycle(a.minutes, False)
            except Exception as e:                                  # noqa: BLE001 - a failed cycle never kills the daemon
                print(f"cycle failed: {e}", file=sys.stderr)
            time.sleep(a.every_hours * 3600)
    elif a.cmd == "bench":
        bench_words(a.words)
    elif a.cmd == "rollback":
        print(rollback())
    elif a.cmd == "diagnose":
        print(diagnose())
    elif a.cmd == "plan":
        hw = probe()
        print(hw)
        print(make_plan(hw, a.minutes, calibrate(), a.force))
    elif a.cmd == "schedule":
        for k, v in schedule_commands(a.every_hours, a.minutes).items():
            print(f"[{k}]\n{v}\n")
    else:
        st = load_state()
        print(f"rules: {len(st['rules'])}  quarantined: {len(st['quarantine'])}  params overlay: {len(st['params'])}")
        h = state_dir() / "history.jsonl"
        print(f"cycles: {len(h.read_text().splitlines()) if h.exists() else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
