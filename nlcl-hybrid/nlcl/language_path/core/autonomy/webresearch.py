"""Open-world rule growth: the autonomy layer that goes to the INTERNET.

The locked corpus gives the three levels their guarantees, but a locked
vocabulary also means a user sentence containing a word the system has never
seen ("create a quadcopter called scout") can only end in a question.  This
module closes that gap WITHOUT giving up the gate:

    unknown word  ->  research it on the open web (Free Dictionary API,
                      Wiktionary, Wikipedia — first source that answers wins)
                 ->  propose a rule growth: lexicon rewrites + (if needed) a
                      new kind registered in the matching domain module
                 ->  COMMIT THE GROWTH THROUGH THE SAME INVARIANCE GATES:
                        G1  anchor replay   — a fixed anchor scenario must
                              produce IDENTICAL verdicts under the grown
                              stack (no legit op may start being refused, no
                              pollution may start being accepted)
                        G2  model integrity — the rebuilt token model may not
                              lose more than 0.02 held-out cosine (or gain
                              more than 0.02 held-out mse) vs. the boot stack
                        G3  locked rules    — a growth that would rewrite a
                              word the locked corpus already knows is refused
                        G4  utility         — the grown rules must actually
                              parse the sentence that triggered them
                 ->  rebuild the stack (operator families + token tensor
                      model refitted WITH the synthesized pairs), persist the
                      learned words to a growth ledger (nlcl_growth.json) and
                      replay them on every boot.

So the system really does "enter the internet, add and rebuild its own
rules" — but every byte it brings home has to pass the invariance gate
first, and a growth that would break a guarantee is refused.

Sources.  The ladder is broad on purpose (v2.9): Free Dictionary API,
Wiktionary, Wikipedia, Datamuse, DuckDuckGo Instant Answers, Wikipedia and
Wiktionary search, the DuckDuckGo HTML endpoint and Bing HTML — with
headword variants (singular/plural) and two-word compound windows, so words
that are not dictionary headwords (brand names, new devices, compounds)
still come home with evidence.  The first rung that answers wins; everything
is cached in the growth ledger, and a small seed cache of REAL fetched
definitions is baked in so the offline path (sandboxed runs, the scripted
benchmark, tests) is deterministic and still web-grounded: it is the same
knowledge, fetched earlier.

    python -m nlcl                       # then type: create a quadcopter called scout
    python -m nlcl invariance autonomy --scenario open-world   # scripted, offline

v3.1: `RuleGrowth.grow` now delegates to the AUTONOMOUS RESEARCH LOOP
(nlcl.autonomy.research) — the 4-ring engine (plan -> retrieve -> distill ->
reflexive test) with metacognitive source routing (meta_memory.json), the
L1-L4 source matrix below, E1-E4 evidence grading, vector-based conflict
resolution, the shadow-stack gate test and the negative cache.  This module
keeps the primitives the rings are built on: the source ladder, the
proposal builders and the invariance-gate plumbing (G1/G2 refit + anchor
replay, G3 row safety, G4 re-interpretation).
"""
from __future__ import annotations

import html
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path

# --------------------------------------------------------------------- seed
# Real responses of api.dictionaryapi.dev (fetched 2026-12-08, trimmed to the
# fields the researcher uses).  This is the OFFLINE cache: same knowledge,
# fetched earlier — so sandboxed / no-network runs stay deterministic.
SEED_CACHE: dict[str, dict] = {
    "quadcopter": {"meanings": [
        {"pos": "noun", "defs": ["A rotorcraft propelled by four rotors."],
         "syns": ["quad", "quadricopter", "drone"]}]},
    "drone": {"meanings": [
        {"pos": "noun", "defs": ["A male ant, bee or wasp, which does not work but can fertilize the queen bee."],
         "syns": ["drone"]},
        {"pos": "noun", "defs": ["A pilotless aircraft controlled remotely; an unmanned aerial vehicle."],
         "syns": ["UAV", "UAS", "quadcopter"]},
        {"pos": "verb", "defs": ["To kill with a missile fired by unmanned aircraft."], "syns": []}]},
    "lidar": {"meanings": [
        {"pos": "noun", "defs": ["The optical analogue of radar, using intense pulses of laser light to measure "
                                 "the composition and structure of the atmosphere."],
         "syns": ["laser", "radar"]}]},
    "thermostat": {"meanings": [
        {"pos": "noun", "defs": ["A device that automatically responds to changes in temperature by activating "
                                 "a heating or cooling system to maintain a desired temperature."],
         "syns": ["sensor", "regulator"]}]},
    "webcam": {"meanings": [
        {"pos": "noun", "defs": ["A video camera whose output may be viewed in real time over a computer network, "
                                 "especially over the World Wide Web."],
         "syns": ["camera"]}]},
    "rover": {"meanings": [
        {"pos": "noun", "defs": ["One who roves, a wanderer, a nomad.",
                                 "A vehicle for exploring the surface of a planet."],
         "syns": ["wanderer", "vehicle"]}]},
    "blimp": {"meanings": [
        {"pos": "noun", "defs": ["An airship constructed with a non-rigid lifting agent container."],
         "syns": ["airship", "dirigible"]}]},
    "holodeck": {"meanings": [
        {"pos": "noun", "defs": ["A room that provides holographic simulations for recreation, training, etc."],
         "syns": ["simulation", "hologram"]}]},
    "spawn": {"meanings": [
        {"pos": "verb", "defs": ["To produce or deposit (eggs) in water.",
                                 "To generate, bring into being, especially non-mammalian beings in very large "
                                 "numbers."],
         "syns": ["generate", "produce"]}]},
    "eradicate": {"meanings": [
        {"pos": "verb", "defs": ["To pull up by the roots; to uproot.",
                                 "To destroy completely; to reduce to nothing radically; to extirpate."],
         "syns": ["uproot", "extirpate", "eliminate"]}]},
    "fabricate": {"meanings": [
        {"pos": "verb", "defs": ["To form into a whole by uniting its parts; to construct; to build.",
                                 "To form by art and labor; to manufacture; to produce."],
         "syns": ["construct", "build", "manufacture"]}]},
    "crimson": {"meanings": [
        {"pos": "noun", "defs": ["A deep, slightly bluish red."], "syns": ["red"]},
        {"pos": "adjective", "defs": ["Having a deep red colour."], "syns": ["red"]}]},
    "originate": {"meanings": [
        {"pos": "verb", "defs": ["To cause to be, to bring into existence; to produce, initiate."],
         "syns": ["begin", "initiate", "produce"]}]},
}

# Distilled web knowledge (dictionary definitions + Wikipedia categories of
# the seed words, collapsed to single tokens): gloss token -> domain score.
DOMAIN_HINTS: dict[str, dict[str, float]] = {
    "embedded": {"rotor": 1, "rotorcraft": 1, "quadcopter": 1, "drone": 1, "uav": 1,
                 "aircraft": 1, "unmanned": 1, "laser": 1, "lidar": 1, "radar": 1,
                 "sensor": 1, "thermostat": 1, "temperature": 1, "device": 1,
                 "microcontroller": 1, "firmware": 1, "telemetry": 1, "propeller": 1,
                 "battery": 1, "motor": 1, "robot": 1, "robotics": 1, "rover": 1,
                 "webcam": 1, "camera": 1, "peripheral": 1, "pin": 1, "gpio": 1,
                 "arduino": 1, "esp32": 1, "esp8266": 1, "stm32": 1, "soc": 1,
                 "chip": 1, "board": 1, "uart": 1, "i2c": 1, "spi": 1, "pwm": 1,
                 "servo": 1, "actuator": 1, "relay": 1, "led": 1, "buzzer": 1,
                 "bluetooth": 1, "wifi": 1, "wireless": 1, "iot": 1, "edge": 1,
                 "interrupt": 1, "timer": 1, "adc": 1, "dac": 1, "rtc": 1,
                 "bootloader": 1, "flash": 1, "memory": 1, "charger": 1,
                 "voltage": 1, "current": 1, "power": 1, "signal": 1,
                 "controller": 1, "shield": 1, "breakout": 1, "module": 1,
                 "wearable": 2, "fitness": 2, "tracker": 2, "activity": 2,
                 "watch": 1, "wrist": 1, "band": 1, "monitoring": 1},
    "3d": {"holodeck": 1, "holographic": 1, "hologram": 1, "simulation": 1,
           "simulations": 1, "immersive": 1, "virtual": 1, "render": 1, "mesh": 1,
           "airship": 1, "dirigible": 1, "blimp": 1, "scene": 1, "vertex": 1,
           "shader": 1, "texture": 1, "lighting": 1, "animation": 1, "rig": 1,
           "polygon": 1, "geometry": 1, "vr": 1, "ar": 1, "physics": 1,
           "collision": 1, "raytracing": 1, "gpu": 1, "model": 1, "twin": 1},
    "game": {"gameplay": 1, "player": 1, "boss": 1, "level": 1, "sprite": 1,
             "quest": 1, "arcade": 1, "enemy": 1, "npc": 1,
             "inventory": 1, "coin": 1, "weapon": 1, "platformer": 1,
             "tilemap": 1, "gamepad": 1, "multiplayer": 1, "character": 1,
             "avatar": 1, "world": 1},
             # NOTE: stat words (health/mana/score/speed) are deliberately NOT
             # hints: in user sentences they are PROPERTIES ("with health
             # 100"), and growing them as kinds would reshape that parse
    "python": {"script": 1, "server": 1, "dashboard": 1, "api": 1, "queue": 1,
               "pipeline": 1, "flask": 1, "django": 1, "fastapi": 1, "pandas": 1,
               "numpy": 1, "database": 1, "web": 1, "crawler": 1, "automation": 1,
               "bot": 1, "cli": 1, "package": 1, "function": 1, "class": 1,
               "thread": 1, "async": 1, "socket": 1, "rest": 1, "endpoint": 1,
               "library": 1, "interpreter": 1, "notebook": 1},
    "cpp": {"native": 1, "compile": 1, "engine": 1, "kalman": 1, "performance": 1,
            "pointer": 1, "template": 1, "cuda": 1, "simd": 1, "driver": 1,
            "kernel": 1, "optimization": 1, "concurrency": 1, "binary": 1},
    "app": {"window": 1, "button": 1, "dialog": 1, "form": 1, "ui": 1,
            "widget": 1, "menu": 1, "toolbar": 1, "layout": 1, "theme": 1,
            "desktop": 1, "mobile": 1, "notification": 1, "settings": 1,
            "login": 1, "profile": 1, "pwa": 1, "interface": 1},
    "os": {"shell": 1, "cron": 1, "process": 1, "file": 1, "directory": 1,
           "backup": 1, "service": 1, "daemon": 1, "log": 1, "permission": 1,
           "user": 1, "mount": 1, "terminal": 1, "command": 1, "schedule": 1,
           "monitor": 1, "archive": 1, "sync": 1, "download": 1, "upload": 1},
    "cad": {"part": 1, "bracket": 1, "enclosure": 1, "gear": 1, "hinge": 1,
            "parametric": 1, "dimension": 1, "sketch": 1, "extrude": 1,
            "fillet": 1, "assembly": 1, "tolerance": 1, "surface": 1,
            "solid": 1, "laser": 1, "print": 1, "cad": 1, "model": 1},
    "hardware": {"verilog": 1, "rtl": 1, "fpga": 1, "register": 1, "clock": 1,
                 "testbench": 1, "synthesis": 1, "gate": 1, "flip": 1, "flop": 1,
                 "multiplexer": 1, "adder": 1, "counter": 1, "finite": 1,
                 "state": 1, "machine": 1, "ram": 1, "rom": 1, "alu": 1, "bus": 1,
                 "timing": 1, "reset": 1, "fifo": 1, "hdl": 1, "asic": 1},
}

# gloss token -> ATOMIC verb head (extends nlcl.tokens.ATOMIC word lists)
VERB_HINTS: dict[str, str] = {
    "produce": "CREATE", "generate": "CREATE", "manufacture": "CREATE",
    "instantiate": "CREATE", "form": "CREATE", "unite": "CONNECT",
    "assemble": "CREATE", "construct": "CREATE", "initiate": "CREATE",
    "establish": "CREATE", "launch": "CREATE", "deploy": "CREATE",
    "init": "CREATE", "originate": "CREATE", "bring": "CREATE",
    "kill": "DELETE",
    "uproot": "DELETE", "extirpate": "DELETE", "eliminate": "DELETE",
    "annihilate": "DELETE", "erase": "DELETE", "remove": "DELETE",
    "destroy": "DELETE", "discard": "DELETE", "abolish": "DELETE",
    "detach": "DISCONNECT", "disconnect": "DISCONNECT", "unplug": "DISCONNECT",
    "sever": "DISCONNECT", "unwire": "DISCONNECT",
    "modify": "SET", "adjust": "SET", "configure": "SET", "tune": "SET",
    "change": "SET", "update": "SET", "alter": "SET", "calibrate": "SET",
    "assign": "SET", "amend": "SET", "revise": "SET",
    "link": "CONNECT", "connect": "CONNECT", "attach": "CONNECT",
    "join": "CONNECT", "couple": "CONNECT", "pair": "CONNECT",
    "bind": "CONNECT", "wire": "CONNECT", "hook": "CONNECT",
    "compile": "BUILD", "export": "BUILD", "emit": "BUILD", "codegen": "BUILD",
    "execute": "RUN", "simulate": "RUN", "evaluate": "RUN", "start": "RUN",
    "stop": "RUN", "reboot": "RUN",
}

_STOP = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "by", "or",
         "and", "is", "are", "be", "been", "being", "which", "that", "who",
         "its", "it", "as", "at", "into", "from", "not", "but", "can", "may",
         "especially", "usually", "etc", "eg", "ie", "very", "some", "any",
 "one", "ones", "someone", "something", "thing", "things", "part", "parts",
         "water", "large", "small", "deep", "slightly", "slightly",
         "called", "named", "call", "name"}

_MAX_LEDGER_WORDS = 64


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z_-]*", text.lower()) if w not in _STOP and len(w) > 2]


def _singular(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _html_text(s: str) -> str:
    """Strip tags, unescape entities and collapse whitespace."""
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def _page_text(page: str) -> str:
    """Readable text of a WHOLE page: drop script/style blocks first."""
    page = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ",
                  page or "")
    return _html_text(page)


# --------------------------------------------------------------------- hit
@dataclass
class WordHit:
    """One researched word: every meaning the source gave us."""
    word: str
    source: str                                   # dictionaryapi | wiktionary | wikipedia | cache | offline
    meanings: list[dict] = field(default_factory=list)   # {pos, defs, syns}

    @property
    def pos(self) -> str:
        return (self.meanings[0]["pos"] if self.meanings else "")

    @property
    def gloss(self) -> str:
        return (self.meanings[0]["defs"][0] if self.meanings and self.meanings[0]["defs"] else "")

    def all_tokens(self) -> list[str]:
        out = [self.word.lower()]
        for m in self.meanings:
            out += [s.lower() for s in m.get("syns", [])]
            for d in m.get("defs", []):
                out += _tokens(d)
        return out


class WebResearcher:
    """Research a word across the OPEN WEB; degrade gracefully to the cache.

    The source ladder is deliberately broad so that user words which are not
    dictionary headwords — brand names, new devices, slang, multi-word phrases
    — still come home with evidence:

        dictionaryapi -> wiktionary -> wikipedia -> datamuse
        -> duckduckgo instant answers -> wikipedia search -> wiktionary search
        -> duckduckgo html -> bing

    The first rung that answers wins; later rungs are fallbacks, so a normal
    dictionary word costs one request.  Every answer is cached in the growth
    ledger, so a word is researched once.
    """

    TIMEOUT = 5.0
    BUDGET = 9.0          # seconds; stop climbing the ladder after this

    def __init__(self, offline: bool | None = None, cache: dict | None = None,
                 endpoints: dict[str, str] | None = None, progress=None):
        # offline=None -> the NLCL_GROWTH_OFFLINE environment variable decides;
        # an explicit True/False always wins (tests use both)
        self.offline = bool(offline) if offline is not None \
            else bool(os.environ.get("NLCL_GROWTH_OFFLINE"))
        self.cache: dict[str, dict] = cache if cache is not None else {}
        self.progress = progress or (lambda *_: None)
        # endpoints are injectable so tests can point the researcher at a
        # local mock server instead of the real internet
        self.endpoints = {
            "dictionaryapi": "https://api.dictionaryapi.dev/api/v2/entries/en/{w}",
            "wiktionary": "https://en.wiktionary.org/api/rest_v1/page/definition/{w}",
            "wikipedia": "https://en.wikipedia.org/api/rest_v1/page/summary/{w}",
            "datamuse": "https://api.datamuse.com/words?sp={w}&md=d&max=1",
            "duckduckgo": "https://api.duckduckgo.com/?q={w}&format=json&no_html=1&skip_disambig=0",
            "wikipedia_search": ("https://en.wikipedia.org/w/api.php?action=query"
                                 "&list=search&srsearch={w}&format=json&srlimit=3"),
            "wiktionary_search": ("https://en.wiktionary.org/w/api.php?action=query"
                                  "&list=search&srsearch={w}&format=json&srlimit=3"),
            "duckduckgo_html": "https://html.duckduckgo.com/html/?q={w}",
            "bing": "https://www.bing.com/search?q={w}",
            "stackoverflow": ("https://api.stackexchange.com/2.3/search/advanced"
                              "?order=desc&sort=relevance&q={w}&site=stackoverflow"
                              "&pagesize=3&filter=!)Q2B_An3-)Om0Q3wIe4a"),
            "github": "https://api.github.com/search/repositories?q={w}&per_page=3",
        }
        if endpoints:
            self.endpoints.update(endpoints)

    # ---------------------------------------------------------------- api
    def research(self, word: str) -> WordHit | None:
        w = word.strip().lower()
        if not w:
            return None
        if w in self.cache:
            return WordHit(w, "cache", self.cache[w]["meanings"])
        if w in SEED_CACHE:
            return WordHit(w, "offline", SEED_CACHE[w]["meanings"])
        if self.offline:
            return None
        t0 = time.time()
        meanings: list[dict] = []
        source = ""
        # ---- rung 1: dictionary / encyclopedia headwords (definition quality)
        for name in ("dictionaryapi", "wiktionary", "wikipedia", "datamuse"):
            if time.time() - t0 > self.BUDGET:
                break
            self.progress(f"[research] {w}: asking {name} ...")
            for q in self._queries(w):
                hit = getattr(self, f"_from_{name}")(q)
                if hit is not None and hit.meanings:
                    if not meanings:
                        source = name
                    meanings.extend(hit.meanings)
                    break
            if len(meanings) >= 2:
                break
        # ---- rung 2: open-web search (for words that are not headwords)
        if not meanings:
            for name in ("duckduckgo", "wikipedia_search", "wiktionary_search",
                         "duckduckgo_html", "bing"):
                if time.time() - t0 > self.BUDGET:
                    break
                self.progress(f"[research] {w}: searching {name} ...")
                hit = getattr(self, f"_from_{name}")(w)
                if hit is not None and hit.meanings:
                    source = name
                    meanings = hit.meanings
                    break
        if not meanings:
            return None
        merged = self._merge(meanings)
        if not merged:
            return None
        self.cache[w] = {"meanings": merged}
        return WordHit(w, source or "web", merged)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _queries(w: str) -> list[str]:
        """Headword variants worth asking a dictionary about."""
        out = [w]
        for form in (_singular(w), w + "s", w + "es"):
            if form and form.lower() not in out:
                out.append(form.lower())
        return out[:3]

    @staticmethod
    def _merge(meanings: list[dict]) -> list[dict]:
        out, seen = [], set()
        for m in meanings:
            pos = (m.get("pos") or "").lower()
            defs = [d for d in (m.get("defs") or []) if isinstance(d, str) and d.strip()]
            syns = [s for s in (m.get("syns") or []) if isinstance(s, str) and s.strip()]
            if not defs and not syns:
                continue
            key = (pos, tuple(d.strip().lower()[:80] for d in defs[:2]))
            if key in seen:
                continue
            seen.add(key)
            out.append({"pos": pos or "noun", "defs": defs[:6], "syns": syns[:12]})
            if len(out) >= 8:
                break
        return out

    def _get(self, url: str) -> dict | list | None:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "nlcl-open-world-growth/2.9 (rule research)",
                              "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            return None

    def _fetch(self, url: str) -> str:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "nlcl-open-world-growth/2.9 (rule research)",
                              "Accept": "text/html,application/xhtml+xml",
                              "Accept-Language": "en-US,en;q=0.9"})
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            return ""

    # ------------------------------------------------------------ sources
    def _from_dictionaryapi(self, w: str) -> WordHit | None:
        data = self._get(self.endpoints["dictionaryapi"].format(w=urllib.parse.quote(w)))
        if isinstance(data, dict):                     # tolerate a bare entry
            data = [data]
        if not isinstance(data, list) or not data:
            return None
        meanings = []
        for m in (data[0] or {}).get("meanings", []):
            defs = [d.get("definition", "") for d in m.get("definitions", [])][:6]
            syns = [s for s in m.get("synonyms", []) if isinstance(s, str)][:12]
            if defs or syns:
                meanings.append({"pos": m.get("partOfSpeech", ""), "defs": defs, "syns": syns})
        return WordHit(w, "dictionaryapi", meanings) if meanings else None

    def _from_wiktionary(self, w: str) -> WordHit | None:
        data = self._get(self.endpoints["wiktionary"].format(w=urllib.parse.quote(w)))
        if not isinstance(data, dict):
            return None
        en = data.get("en") or []
        meanings = []
        for grp in en[:6]:
            defs, syns = [], []
            for d in grp.get("definitions", [])[:4]:
                defin = re.sub(r"<[^>]+>", "", d.get("definition", ""))
                if defin:
                    defs.append(defin.strip()[:220])
            for s in grp.get("parsedDefinitions", [])[:1]:
                syns += [x for x in re.findall(r"[a-z]{3,}", s.get("definition", "").lower())][:6]
            pos = (grp.get("partOfSpeech") or "").lower()
            pos = {"noun": "noun", "verb": "verb", "adjective": "adjective"}.get(pos, pos)
            if defs:
                meanings.append({"pos": pos, "defs": defs, "syns": syns})
        return WordHit(w, "wiktionary", meanings) if meanings else None

    def _from_wikipedia(self, w: str) -> WordHit | None:
        data = self._get(self.endpoints["wikipedia"].format(w=urllib.parse.quote(w)))
        if not isinstance(data, dict) or data.get("type") == "https://mediawiki.org/wiki/HyperSwitch/errors/not_found":
            return None
        extract = data.get("extract") or ""
        if not extract:
            return None
        sentences = [s.strip() for s in re.split(r"(?<=[.!?]) ", extract) if s.strip()][:3]
        return WordHit(w, "wikipedia", [{"pos": "noun", "defs": sentences,
                                         "syns": data.get("description", "").split()[:4]}])

    def _from_datamuse(self, w: str) -> WordHit | None:
        """Datamuse: WordNet-style definitions, strong for compounds and tech."""
        data = self._get(self.endpoints["datamuse"].format(w=urllib.parse.quote(w)))
        if not isinstance(data, list) or not data:
            return None
        meanings: dict[str, dict] = {}
        for item in data[:1]:
            for d in item.get("defs") or []:
                if not isinstance(d, str) or "\t" not in d:
                    continue
                p, defin = d.split("\t", 1)
                pos = {"n": "noun", "v": "verb", "adj": "adjective",
                       "adv": "adverb"}.get(p.strip().lower(), "noun")
                slot = meanings.setdefault(pos, {"pos": pos, "defs": [], "syns": []})
                if defin.strip():
                    slot["defs"].append(defin.strip()[:220])
        return WordHit(w, "datamuse", list(meanings.values())) if meanings else None

    def _from_duckduckgo(self, w: str) -> WordHit | None:
        """DuckDuckGo Instant Answer API (no key): abstracts, definitions, topics."""
        data = self._get(self.endpoints["duckduckgo"].format(w=urllib.parse.quote_plus(w)))
        if not isinstance(data, dict):
            return None
        defs: list[str] = []
        for key in ("Definition", "AbstractText", "Answer"):
            v = data.get(key)
            if isinstance(v, str) and v.strip():
                defs.append(v.strip())
            elif isinstance(v, dict):
                t = v.get("value") or v.get("text") or v.get("Definition")
                if isinstance(t, str) and t.strip():
                    defs.append(t.strip())
        for topic in (data.get("RelatedTopics") or [])[:4]:
            if isinstance(topic, dict):
                t = topic.get("Text") or ""
                if t.strip():
                    defs.append(_html_text(t))
        defs = [d for d in defs if len(d) > 8][:5]
        return WordHit(w, "duckduckgo", [{"pos": "noun", "defs": defs, "syns": []}]) if defs else None

    def _from_wikipedia_search(self, w: str) -> WordHit | None:
        """Search Wikipedia when the word is not an exact page title."""
        data = self._get(self.endpoints["wikipedia_search"].format(w=urllib.parse.quote_plus(w)))
        hits = ((data or {}).get("query") or {}).get("search") if isinstance(data, dict) else None
        if not hits:
            return None
        title = hits[0].get("title") or ""
        if title:
            hit = self._from_wikipedia(title)
            if hit is not None:
                hit.source = "wikipedia_search"
                return hit
        defs = [_html_text(h.get("snippet", "")) for h in hits[:3]]
        defs = [d for d in defs if d]
        return WordHit(w, "wikipedia_search", [{"pos": "noun", "defs": defs, "syns": []}]) if defs else None

    def _from_wiktionary_search(self, w: str) -> WordHit | None:
        data = self._get(self.endpoints["wiktionary_search"].format(w=urllib.parse.quote_plus(w)))
        hits = ((data or {}).get("query") or {}).get("search") if isinstance(data, dict) else None
        if not hits:
            return None
        title = hits[0].get("title") or ""
        if title:
            hit = self._from_wiktionary(title)
            if hit is not None:
                hit.source = "wiktionary_search"
                return hit
        defs = [_html_text(h.get("snippet", "")) for h in hits[:3]]
        defs = [d for d in defs if d]
        return WordHit(w, "wiktionary_search", [{"pos": "noun", "defs": defs, "syns": []}]) if defs else None

    def _from_duckduckgo_html(self, w: str) -> WordHit | None:
        """The HTML endpoint: real web snippets for words no API knows."""
        page = self._fetch(self.endpoints["duckduckgo_html"].format(w=urllib.parse.quote_plus(w)))
        if not page:
            return None
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
        defs = [_html_text(s) for s in snippets]
        defs = [d for d in defs if len(d) > 15][:5]
        return WordHit(w, "duckduckgo_html", [{"pos": "noun", "defs": defs, "syns": []}]) if defs else None

    def _from_bing(self, w: str) -> WordHit | None:
        """Bing HTML results as a last resort (no key, no scraping limits)."""
        page = self._fetch(self.endpoints["bing"].format(w=urllib.parse.quote_plus(w)))
        if not page:
            return None
        blocks = re.findall(r'<li class="b_algo".*?</li>', page, re.S)
        defs = []
        for b in blocks[:5]:
            m = re.search(r"<p[^>]*>(.*?)</p>", b, re.S)
            if m:
                t = _html_text(m.group(1))
                if len(t) > 15:
                    defs.append(t)
        return WordHit(w, "bing", [{"pos": "noun", "defs": defs, "syns": []}]) if defs else None

    # -------------------------------------------------- v3.1 L3 sources
    def _from_stackoverflow(self, w: str) -> WordHit | None:
        """Stack Overflow API (no key): how engineers actually describe X."""
        data = self._get(self.endpoints["stackoverflow"].format(
            w=urllib.parse.quote_plus(w)))
        items = data.get("items") if isinstance(data, dict) else None
        if not items:
            return None
        defs, syns = [], []
        for it in items[:3]:
            title = _html_text(it.get("title", ""))
            body = _page_text(it.get("body", ""))
            text = (title + (" — " + body[:180] if body else "")).strip()
            if len(text) > 15:
                defs.append(text[:240])
            syns += [t for t in it.get("tags", [])][:4]
        return WordHit(w, "stackoverflow",
                       [{"pos": "noun", "defs": defs, "syns": syns}]) if defs else None

    def _from_github(self, w: str) -> WordHit | None:
        """GitHub repo search: what the word names in real codebases."""
        data = self._get(self.endpoints["github"].format(
            w=urllib.parse.quote_plus(w)))
        items = data.get("items") if isinstance(data, dict) else None
        if not items:
            return None
        defs, syns = [], []
        for it in items[:3]:
            d = (it.get("description") or "").strip()
            if d:
                defs.append(d[:240])
            syns += [t for t in it.get("topics", [])][:4]
        return WordHit(w, "github",
                       [{"pos": "noun", "defs": defs, "syns": syns}]) if defs else None

    def _from_wordnet(self, w: str) -> WordHit | None:
        """WordNet via nltk, when the local corpus is installed (optional)."""
        try:
            from nltk.corpus import wordnet  # type: ignore
        except Exception:
            return None
        try:
            synsets = wordnet.synsets(w)[:6]
        except Exception:
            return None
        if not synsets:
            return None
        meanings: dict[str, dict] = {}
        for s in synsets:
            pos = {"n": "noun", "v": "verb", "a": "adjective",
                   "s": "adjective", "r": "adverb"}.get(s.pos(), "noun")
            if pos == "adverb":
                continue
            slot = meanings.setdefault(pos, {"pos": pos, "defs": [], "syns": []})
            if s.definition():
                slot["defs"].append(s.definition()[:220])
            slot["syns"] += [l.name().lower().replace("_", " ")
                              for l in s.lemmas()][:4]
        return WordHit(w, "wordnet", list(meanings.values())) if meanings else None

    # -------------------------------------------------- deep fetch (L4)
    def deep_fetch(self, url: str) -> str:
        """The L4 mandate: fetch a real page and return its readable text
        (scripts/styles stripped) — snippets are never evidence."""
        page = self._fetch(url)
        return _page_text(page)[:6000] if page else ""


# ---------------------------------------------------------------- proposal
@dataclass
class GrowthProposal:
    word: str
    pos: str                                       # noun | verb | adjective
    gloss: str
    source: str
    domain: str | None = None                      # nouns: the matching domain
    kind: str = ""                                 # canonical kind, or the word itself
    new_kind: bool = False                         # kind registered by growth
    props_from: str = ""                          # registered kind inherits these props
    verb: str = ""                                 # verbs: the ATOMIC head word
    rows: list[tuple[str, str]] = field(default_factory=list)    # lexicon rewrites
    examples: list[str] = field(default_factory=list)            # synthesized corpus pairs

    def mapping(self) -> str:
        if self.pos == "verb":
            return f"{self.word}->{self.verb} ({self.source})"
        if self.pos == "adjective":
            return f"{self.word}->{self.kind} ({self.source})"
        like = f", behaves like '{self.props_from}'" if self.props_from else ""
        return f"{self.word}->{self.domain}/{self.kind} (new kind{like}) ({self.source})"


def _module_vocab(mod) -> tuple[dict[str, float], set[str]]:
    """token -> weight for one domain module (kinds > keywords > aliases)."""
    scores: dict[str, float] = {}
    for k in mod.kinds:
        if str(k).lower() == "object":      # the generic kind every module
            continue                        # registers; it discriminates nothing
        scores[str(k).lower()] = max(scores.get(str(k).lower(), 0.0), 3.0)
    for k in mod.keywords:
        scores[str(k).lower()] = max(scores.get(str(k).lower(), 0.0), 2.5)
    for k in (mod.name, mod.title, *mod.aliases):
        for t in _tokens(str(k)) or [str(k).lower()]:
            scores[t] = max(scores.get(t, 0.0), 2.0)
    return scores, set(scores)


def _pos_tokens(hit: WordHit, pos: str) -> list[str]:
    """Tokens of ONE part of speech only, deduped in first-seen order.

    A noun proposal must not ride on the verb definitions of the same word
    (and vice versa): 'turn' the verb ("rotate") says nothing about which
    domain 'turn' the noun ("a change of direction") belongs to.
    """
    out = [hit.word.lower()]
    for m in hit.meanings:
        if (m.get("pos") or "").lower() != pos:
            continue
        out += [s.lower() for s in m.get("syns", [])]
        for d in m.get("defs", []):
            out += _tokens(d)
    return list(dict.fromkeys(out))


def propose_growth(hit: WordHit, modules: dict) -> GrowthProposal | None:
    """Turn one researched word into a rule-growth proposal (or None)."""
    word = hit.word
    poses = {m["pos"] for m in hit.meanings}
    # ---- 1) noun -> domain + kind (only when the source says it IS a noun)
    if "noun" in poses:
        prop = _propose_noun(hit, _pos_tokens(hit, "noun"), modules)
        if prop is not None:
            return prop
    # ---- 2) verb -> ATOMIC action head (only when it IS a verb)
    if "verb" in poses:
        prop = _propose_verb(hit, _pos_tokens(hit, "verb"))
        if prop is not None:
            return prop
    # ---- 3) adjective -> color / degree word
    if "adjective" in poses:
        prop = _propose_adjective(hit, _pos_tokens(hit, "adjective"))
        if prop is not None:
            return prop
    return None


# only ACTION heads — grammar tokens (WITH/TO/NAMED/...) never grow a verb
_ACTION_HEADS = ("CREATE", "DELETE", "CONNECT", "DISCONNECT", "SET", "MOVE",
                 "RENAME", "BUILD", "RUN")


def _propose_noun(hit: WordHit, toks: list[str], modules: dict) -> GrowthProposal | None:
    word = hit.word
    ranked = []                      # (score, domain, support tokens)
    for name, mod in modules.items():
        scores, vocab = _module_vocab(mod)
        s = 0.0
        support: set[str] = set()
        for t in toks:
            for form in dict.fromkeys((t, _singular(t))):   # each variant once
                if form in scores:
                    s += scores[form]
                    support.add(form)
                elif form in DOMAIN_HINTS.get(name, {}):
                    # the researched word ITSELF naming this domain's concept
                    # ('lidar'/'rover' are literally embedded-hints tokens) is
                    # direct evidence and outranks any single gloss word;
                    # a gloss word merely mentioning the domain does not
                    w = 4.0 * DOMAIN_HINTS[name][form] if form == word \
                        else DOMAIN_HINTS[name][form]
                    s += w
                    support.add(form)
        if s > 0:
            ranked.append((s, name, support))
    if not ranked:
        return None
    ranked.sort(key=lambda r: -r[0])
    best_score, best_dom, best_support = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_score < 2.0 or best_score < second + 1.0:
        return None
    if len(best_support) < 2 and word not in best_support:
        return None            # ONE incidental gloss word is not a domain
    if word in best_support and len(best_support) < 2 and second > 0:
        # the word names the domain but nothing else corroborates it: only
        # commit when the runner-up is not right behind (rover: embedded 4
        # via the word itself vs cpp 'vehicle' 3 commits; a 4-vs-3.5 would not)
        if best_score < second + 1.0:
            return None
    mod = modules[best_dom]
    canonical = next((k.lower() for k in mod.kinds
                      if k.lower() in toks or _singular(k.lower()) in toks), "")
    # the word itself becomes a NEW KIND of the domain (so raw, rewrite-less
    # sessions parse it too); when a known kind appears in the definitions,
    # the new kind inherits its default props and a rewrite row maps to it
    kind = word
    rows = []
    if canonical and canonical != word:
        rows = [(word, canonical), (word + "s", canonical + "s")]
    elif not word.endswith("s"):
        rows = [(word + "s", word)]
    base = f"create a {word} called {word}g1"
    return GrowthProposal(word=word, pos="noun", gloss=hit.gloss, source=hit.source,
                          domain=best_dom, kind=kind, new_kind=True,
                          props_from=canonical, rows=rows,
                          examples=[base, f"set color of {word}g1 to red"])


def _propose_verb(hit: WordHit, toks: list[str]) -> GrowthProposal | None:
    from nlcl.tokens import ATOMIC
    heads: dict[str, float] = {}
    for t in dict.fromkeys(toks):        # dedupe: a word repeated in one gloss
        h = VERB_HINTS.get(t) or VERB_HINTS.get(_singular(t))   # is ONE fact, not two
        if h:
            # a curated action synonym is strong evidence
            heads[h] = heads.get(h, 0.0) + 2.0
        for head, words in ATOMIC.items():
            if head not in _ACTION_HEADS:
                continue
            if t in words or _singular(t) in words:
                # an incidental grammar word in a definition is near-noise:
                # 'hover' -> "place the cursor...", 'turn' -> "move or position"
                # must not become CREATE/MOVE on their own
                heads[head] = heads.get(head, 0.0) + 0.5
    if not heads:
        return None
    head = max(heads, key=lambda h: heads[h])
    if heads[head] < 2.0 or head not in ATOMIC:
        return None                          # only strong synonyms may grow a verb
    verb = ATOMIC[head][0]                      # canonical word, e.g. 'create'
    word = hit.word
    rows = [(word, verb)]
    for suf in ("s", "ed", "ing"):
        rows.append((word + suf, verb))
    return GrowthProposal(word=word, pos="verb", gloss=hit.gloss, source=hit.source,
                          verb=verb, rows=rows, examples=[])


def _propose_adjective(hit: WordHit, toks: list[str]) -> GrowthProposal | None:
    from nlcl.interpreter import COLOR_WORDS
    colors = {t for t in toks if t in COLOR_WORDS}
    if not colors:
        return None
    color = sorted(colors)[0]
    return GrowthProposal(word=hit.word, pos="adjective", gloss=hit.gloss,
                          source=hit.source, kind=color, rows=[(hit.word, color)])


# ------------------------------------------------------------------ ledger
class GrowthLedger:
    """Persistent record of everything the system learned from the web."""

    def __init__(self, path: str | Path | None = None):
        if path is None:                    # None and "default" mean the same
            path = os.environ.get("NLCL_GROWTH_FILE") \
                or str(Path.home() / ".nlcl" / "growth.json")
        self.path = Path(path)
        self.data: dict = {"words": {}, "cache": {}}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {"words": loaded.get("words", {}) or {},
                                 "cache": loaded.get("cache", {}) or {}}
            except Exception:
                pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
        except Exception:
            pass

    def record(self, props: list[GrowthProposal], hits: dict[str, WordHit],
              evidence: dict | None = None) -> None:
        for p in props:
            rec = {
                "pos": p.pos, "gloss": p.gloss[:200], "source": p.source,
                "domain": p.domain, "kind": p.kind, "new_kind": p.new_kind,
                "props_from": p.props_from, "verb": p.verb,
                "rows": [list(r) for r in p.rows],
                "examples": list(p.examples), "committed": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            # v3.1 provenance + gate results (nlcl_growth.json entries;
            # the boot replay only reads the legacy fields, so old ledgers
            # stay forward-compatible)
            if evidence and p.word in evidence:
                rec["provenance"] = dict(evidence[p.word])
            self.data["words"][p.word] = rec
        for w, h in hits.items():
            self.data["cache"][w] = {"meanings": h.meanings}
        self.save()

    def forget(self, word: str) -> bool:
        if word in self.data["words"]:
            self.data["words"].pop(word)
            self.save()
            return True
        return False


# ------------------------------------------------------------------ growth
ANCHOR_STEPS = None          # filled by _anchor_steps() (avoids import cycle)


def _anchor_steps():
    global ANCHOR_STEPS
    if ANCHOR_STEPS is None:
        from .benchmark.sequential import Step
        ANCHOR_STEPS = [
            Step("create a game player called hero with health 100", "grow"),
            Step("create 3 game enemies with health 30", "grow"),
            Step("set speed of hero to 20", "pattern_op"),
            Step("create a python dashboard called monitor", "pollution:foreign_create"),
            Step("delete hero", "pollution:delete"),
        ]
    return ANCHOR_STEPS


def unknown_create_kinds(session, ops) -> list[str]:
    """Kind words of CREATE ops that no domain module can place."""
    out = []
    interp = getattr(session, "interp", None)
    for op in ops:
        kind = getattr(op, "kind", None)
        if op.action == "CREATE" and kind and kind.lower() not in ("object",) \
                and not interp._candidates(kind):
            if kind.lower() not in out:
                out.append(kind.lower())
    return out


def _locked_vocab(modules: dict, session=None) -> set[str]:
    """Every word the locked stack knows (v4.0: the TBSM's `known` set).

    ATOMIC words, learned lexicon rows, module kinds/keywords/aliases/titles,
    color words, and (when a live session is given) entity names + props.
    """
    from nlcl.interpreter import COLOR_WORDS
    from nlcl.lexicon import load as lex_load
    from nlcl.tokens import ATOMIC
    known = set()
    for words in ATOMIC.values():
        known.update(words)
    for a, _b, _n in lex_load():
        known.update(w.lower() for w in a)
    for mod in modules.values():
        known.update(str(k).lower() for k in mod.kinds)
        known.update(str(k).lower() for k in mod.keywords)
        known.update(str(k).lower() for k in mod.aliases)
        known.add(str(mod.name).lower())
        known.update(_tokens(str(mod.title)))
    known.update(w.lower() for w in COLOR_WORDS)
    if session is not None:
        st = getattr(session, "state", None)
        for e in (st.entities.values() if st is not None else []):
            known.add(e.name.lower())
            known.update(str(k).lower() for k in e.props)
    return known


def _unknown_content_words(session, sentence: str, modules: dict) -> list[str]:
    """Content words of a sentence the whole rule stack has never seen."""
    known = _locked_vocab(modules, session)
    # entity names introduced in THIS sentence ("called scout", "named hero")
    # are labels, not concepts to research
    toks = re.findall(r"[A-Za-z][A-Za-z_-]*", sentence.lower())
    labels = {toks[i + 1] for i, t in enumerate(toks[:-1])
              if t in ("called", "named")}
    out = []
    for t in re.findall(r"[A-Za-z][A-Za-z_-]*", sentence):
        tl = t.lower()
        if (len(tl) >= 3 and tl not in known and tl not in labels
                and _singular(tl) not in known and tl not in out):
            out.append(tl)
    return out


def _phrase_candidates(sentence: str, words: list[str]) -> dict[str, list[str]]:
    """Two-word windows around an unknown word, e.g. 'space shuttle'.

    A user word is often only half of a compound; researching the phrase gives
    the dictionary/encyclopedia a much better chance of answering.
    """
    toks = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z_-]*", sentence)]
    out: dict[str, list[str]] = {w: [] for w in words}
    for i, t in enumerate(toks):
        if t not in out:
            continue
        if i + 1 < len(toks) and toks[i + 1] not in _STOP and len(toks[i + 1]) > 2:
            out[t].append(f"{t} {toks[i + 1]}")
        if i > 0 and toks[i - 1] not in _STOP and len(toks[i - 1]) > 2:
            out[t].append(f"{toks[i - 1]} {t}")
    return out


class RuleGrowth:
    """Research unknown words on the web and grow the rules — through the gate.

    v3.1: `grow()` delegates to the Autonomous Research Loop (the 4-ring
    engine in nlcl.autonomy.research).  This class remains the gate plumbing
    the rings call: _apply/_rollback (the shadow stack's write path), _refit
    (G1/G2 model rebuild), _reinterpret (G4), _rows_safe (G3) and the ledger.
    """

    COS_TOL = 0.02      # G2: max held-out cosine the rebuild may lose
    MSE_TOL = 0.02      # G2: max held-out mse the rebuild may gain

    def __init__(self, ctrl, out=None, offline: bool | None = None,
                 ledger_path: str | Path | None = "default", refit: bool = True):
        self.ctrl = ctrl
        self.ev = ctrl.ev
        self.out = out or (lambda *_: None)
        self.refit = refit
        self.sandbox = bool(os.environ.get("NLCL_SANDBOX"))   # :sandbox / --sandbox
        self.stats = {"events": 0, "words": [], "refits": 0, "refusals": 0,
                      "anchor_ok": None, "d_cos": None,
                      "retries": 0, "reflexive": 0, "sandbox_blocks": 0}
        self.base_examples: list = []
        self.current_metrics: dict = {}
        if ledger_path in ("default", None):
            ledger_path = None               # GrowthLedger resolves env/home
        self.ledger = GrowthLedger(ledger_path)
        self.researcher = WebResearcher(offline=offline, cache=self.ledger.data["cache"],
                                        progress=self.out)
        # the 4-ring autonomous research loop (v3.1) — built-in, not a plugin
        from .research.orchestrator import AutonomousResearchLoop
        self.loop = AutonomousResearchLoop(self)

    @property
    def modules(self) -> dict:
        """The live module registry (kind injection mutates it in place)."""
        sess = self.ctrl.session
        if sess is not None and getattr(sess, "interp", None) is not None:
            return sess.interp.modules
        from nlcl import modules as modreg
        return modreg.load_modules()

    # ---------------------------------------------------------------- boot
    def boot(self, examples: list, metrics: dict) -> int:
        """Replay the ledger (boot path): rows, kinds, synthesized pairs.

        Called right after the locked-corpus fit; the grown examples join
        `examples` so the caller's refit BUILDS THEM IN (the "rebuild").
        """
        self.base_examples = list(examples)
        self.current_metrics = dict(metrics or {})
        n = 0
        from nlcl.lexicon import GROWN
        from nlcl.learn import Example
        for word, rec in sorted(self.ledger.data["words"].items()):
            for frm, to in rec.get("rows", []):
                row = ([frm], [to])
                if row not in GROWN:
                    GROWN.append(row)
            if rec.get("new_kind") and rec.get("domain") and rec.get("kind"):
                mod = self.modules.get(rec["domain"])
                if mod is not None and rec["kind"] not in mod.kinds:
                    mod.kinds[rec["kind"]] = dict(
                        mod.kinds.get(rec.get("props_from") or "object", {}))
            for i, s in enumerate(rec.get("examples", [])):
                self.base_examples.append(
                    Example(id=f"growth-{word}-{i}", text=s, split="train",
                            context=[], gold=[s], valid=True, intent=f"growth:{word}"))
            self.stats["words"].append(word)
            n += 1
        if n:
            self._refresh_session_rewrites()
        return n

    # ---------------------------------------------------------------- hook
    def hook(self, sentence: str, unknown_kinds: list[str]):
        """SequentialController entry point: grow what the sentence needs.

        Returns (grew, lines, words, rewritten): `rewritten` is the sentence
        with grown VERB words replaced by their ATOMIC heads — sessions that
        run without lexicon rewrites (the locked benchmark ones) re-interpret
        that; rewrite-enabled sessions apply the grown rows themselves.
        """
        words = [w for w in unknown_kinds if not self._known(w)]
        if not words:
            words = [w for w in _unknown_content_words(self.ctrl.session, sentence,
                                                       self.modules)
                     if not self._known(w)][:4]
        if not words:
            return False, [], [], None
        return self.grow(words, sentence, phrases=_phrase_candidates(sentence, words))

    # ---------------------------------------------------------------- grow
    def grow(self, words: list[str], sentence: str, force: bool = False,
             phrases: dict[str, list[str]] | None = None):
        """The 4-ring autonomous research loop (plan -> retrieve -> distill ->
        reflexive gate test), committing through G1-G4 on a shadow stack."""
        return self.loop.run(words, sentence, force=force, phrases=phrases)

    # ------------------------------------------------------------ internals
    def forget(self, word: str) -> bool:
        """Remove one learned word: ledger entry, grown rows, registered kind,
        and its metacognitive traces (failed hypotheses / negative cache)."""
        w = word.lower()
        rec = self.ledger.data["words"].get(w)
        self.loop.meta.forget(w)
        if rec is None:
            return False
        from nlcl.lexicon import GROWN
        for frm, _to in rec.get("rows", []):
            row = ([frm], [_to])
            if row in GROWN:
                GROWN.remove(row)
        if rec.get("new_kind") and rec.get("domain") and rec.get("kind"):
            mod = self.modules.get(rec["domain"])
            if mod is not None and rec["kind"] in mod.kinds \
                    and rec["kind"] == w:
                mod.kinds.pop(rec["kind"], None)
        self.ledger.forget(w)
        self._refresh_session_rewrites()
        if w in self.stats["words"]:
            self.stats["words"].remove(w)
        return True

    def _known(self, word: str) -> bool:
        w = word.lower()
        return (w in self.ledger.data["words"]
                or any(a == [w] for a, _b in _grown_rows())
                or any(w == str(k).lower() for m in self.modules.values() for k in m.kinds))

    def _rows_safe(self, prop: GrowthProposal) -> bool:
        """G3: the FROM words must be unknown to the locked stack."""
        from nlcl.lexicon import load as lex_load
        from nlcl.tokens import ATOMIC
        locked = {w.lower() for words in ATOMIC.values() for w in words}
        for a, _b, _n in lex_load():
            locked.update(w.lower() for w in a)
        for m in self.modules.values():
            locked.update(str(k).lower() for k in m.kinds)
            locked.update(str(k).lower() for k in m.keywords)
        return all(frm.lower() not in locked for frm, _to in prop.rows)

    def _rewrite_sentence(self, sentence: str, props: list[GrowthProposal]) -> str | None:
        """Replace grown VERB words with their ATOMIC heads (for rewrite-less
        sessions — the locked benchmark ones).  A word in noun position (right
        after a determiner) is never rewritten: the verb row would corrupt it
        ('create a klaxon' -> 'create a create')."""
        verbs = {p.word: p.verb for p in props if p.pos == "verb" and p.verb}
        if not verbs:
            return None
        _DETS = {"a", "an", "the", "every", "each", "this", "that",
                 "these", "those", "another"}
        parts = sentence.split()
        out, changed = [], False
        for i, t in enumerate(parts):
            tl = t.lower().strip(".,;:!?")
            prev = parts[i - 1].lower().strip(".,;:!?") if i > 0 else ""
            if tl in verbs and prev not in _DETS:
                out.append(verbs[tl] + (t[len(tl):] if len(t) > len(tl) else ""))
                changed = True
            else:
                out.append(t)
        return " ".join(out) if changed else None

    def _apply(self, props: list[GrowthProposal]) -> list:
        """Tentatively apply rows + kinds; returns the undo log."""
        from nlcl.lexicon import GROWN
        undo = []
        for p in props:
            for frm, to in p.rows:
                row = ([frm], [to])
                if row not in GROWN:
                    GROWN.append(row)
                    undo.append(("row", row))
            if p.pos == "noun" and p.new_kind and p.domain:
                mod = self.modules.get(p.domain)
                if mod is not None and p.kind not in mod.kinds:
                    mod.kinds[p.kind] = dict(mod.kinds.get(p.props_from or "object", {}))
                    undo.append(("kind", (mod, p.kind)))
        self._refresh_session_rewrites()
        return undo

    def _rollback(self, undo: list) -> None:
        from nlcl.lexicon import GROWN
        for what, obj in reversed(undo):
            if what == "row" and obj in GROWN:
                GROWN.remove(obj)
            elif what == "kind":
                mod, kind = obj
                mod.kinds.pop(kind, None)
        self._refresh_session_rewrites()

    def _reinterpret(self, sentence: str):
        try:
            cands = self.ctrl.session.interpret(sentence)
        except Exception:
            return []
        from .benchmark.corpus_adapter import _state_actions_only
        return _state_actions_only(cands[0].ops) if cands else []

    def _refresh_session_rewrites(self) -> None:
        """Push the grown rows into the live session's rewrite table.

        `kb.rewrites()` returns only the prolog facts (built-in + learned);
        the grown rows live in `nlcl.lexicon.GROWN` and must be appended on
        top — the same precedence `lexicon.rewrites()` uses — or a session
        would never apply the verb rows it just learned.
        """
        s = self.ctrl.session
        rows = [(list(a), list(b), 1) for a, b in _grown_rows()]
        try:
            base = s.kb.rewrites()
        except Exception:
            base = list(getattr(s.rules, "rewrites", None) or [])
        have = {tuple(a) for a, _, _ in base}
        s.rules.rewrites = base + [r for r in rows if tuple(r[0]) not in have]

    def _growth_examples(self, props: list[GrowthProposal]) -> list:
        """Synthesized corpus pairs: everything committed so far + the new proposals."""
        from nlcl.learn import Example
        by_id: dict = {}
        for ex in self.base_examples:                 # corpus (+ ledger replay at boot)
            by_id[ex.id] = ex
        for word, rec in self.ledger.data["words"].items():
            for i, s in enumerate(rec.get("examples", [])):
                eid = f"growth-{word}-{i}"
                if eid not in by_id:
                    by_id[eid] = Example(id=eid, text=s, split="train", context=[],
                                         gold=[s], valid=True, intent=f"growth:{word}")
        for p in props:
            for i, s in enumerate(p.examples):
                eid = f"growth-{p.word}-{i}"
                if eid not in by_id:
                    by_id[eid] = Example(id=eid, text=s, split="train", context=[],
                                         gold=[s], valid=True, intent=f"growth:{p.word}")
        return list(by_id.values())

    def _refit(self, props: list[GrowthProposal]):
        """Rebuild families + token model WITH the synthesized pairs (G1/G2)."""
        from .benchmark.corpus_adapter import build_context_cases, fit_models
        from .core.token_tensor import fit_token_model
        if not self.base_examples:                 # lazy baseline (bench path)
            from nlcl.learn import load_corpus
            self.base_examples = load_corpus()
        if not self.current_metrics:
            _t, _v, met0 = fit_token_model(build_context_cases(self.base_examples, self.ev),
                                            rank=8, epochs=60)
            self.current_metrics = met0
        examples = self._growth_examples(props)
        if len(self.ledger.data["words"]) + len(props) > _MAX_LEDGER_WORDS:
            return None, {}
        try:
            cases = build_context_cases(examples, self.ev)
            models2 = fit_models(cases, "train")
            token2, _vocab, met2 = fit_token_model(cases, rank=8, epochs=60)
            return (models2, token2), met2
        except Exception:
            return None, {}

    def _anchor_verdicts(self, models, token):
        """G1: the fixed anchor scenario under a given (candidate) stack."""
        from .benchmark.sequential import SequentialController
        ctrl = SequentialController(self.ev, models, token_model=token)
        res = ctrl.run(list(_anchor_steps()))
        return ([f"{r['decision']}/{r['path']}" for r in ctrl.rows], res["final_jaccard"])


def _grown_rows() -> list[tuple[list[str], list[str]]]:
    from nlcl.lexicon import GROWN
    return list(GROWN)


def attach_growth(ctrl, offline: bool = True, out=None, ledger_path=None,
                  refit: bool = True) -> RuleGrowth:
    """Wire a RuleGrowth research hook onto a SequentialController."""
    g = RuleGrowth(ctrl, out=out, offline=offline, ledger_path=ledger_path,
                   refit=refit)
    ctrl.research_hook = g.hook
    return g
