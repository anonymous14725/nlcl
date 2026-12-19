"""The LLM Intent Translator (v5.3): unlimited English -> schema-constrained IR.

The LLM is a *translator, never an executor* (invariant I8/I9).  It receives:

  * the sentence,
  * the live vocabulary lock (kinds / domains / operations / properties),
  * a fixed output schema (JSON: ops[] or a typed refusal),

and it must answer at temperature 0 with a pinned seed (determinism, I5).
Its raw output is hashed (LAG1) and handed to the symbolic validator; it is
never executed directly.

``repair()`` is the single bounded repair attempt (I10): it gets the previous
output plus structured validation diagnostics and one instruction to fix the
IR with the allowed vocabulary.  There is no second attempt.

``MockBackend`` is a fully deterministic, offline, scripted backend for tests
and demos: it answers from a fixed {key: reply} table and never touches the
network.  It is only reachable when explicitly requested
(``Session(backend=MockBackend(...))`` or ``NLCL_BACKEND=mock``).
"""
from __future__ import annotations

import hashlib
import json
import re

from ..ir import Op
from ..llm import extract_json
from .vocabulary_lock import VocabularyLock

SEED = 42            # pinned for every translation call (determinism, I5)

TRANSLATOR_PROMPT = """You are the NLCL IR translator. Your only job is to convert one English
sentence into a valid NLCL IR JSON object. You are a translator, never an executor.

OUTPUT SCHEMA (reply with ONLY this JSON, no prose, no markdown):
  {"ops": [ ... ], "refusal": null}
  {"ops": [], "refusal": {"type": "negated_command" | "hypothetical" | "unsupported", "reason": "..."}}

Each op is an object with "action" plus optional fields:
  CREATE  domain, kind, name, props{}, count, parent
  SET     target, props{}, parent
  UNSET   target, props{}
  DELETE  target
  CONNECT target, dst, via, props{fields, baud, port, topic, interval_ms}
  DISCONNECT target, dst
  RENAME  target, name
  BEHAVIOR target, behavior{on, if, do:[actions]}
  DOMAIN  domain
  FOCUS   target
  QUERY   target, props{"prop": <name>}          (read-only: answers a question from state)
  SHOW / BUILD / RUN / UNDO / SOLVE / FIX         (meta; FIX/SOLVE carry "text")

RULES:
- Use ONLY the kinds, domains, operations, properties and protocols listed below (VOCABULARY LOCK).
  Anything not listed is a schema violation.
- If the sentence is a QUESTION, output only QUERY ops (never a SET/CREATE/DELETE).
- If the sentence is NEGATED ("never delete the knight"), output {"refusal": {"type": "negated_command"}}.
- If the sentence is HYPOTHETICAL ("what if ..."), output {"refusal": {"type": "hypothetical"}}.
- If you cannot express the sentence with the allowed vocabulary, output
  {"refusal": {"type": "unsupported", "reason": "<what is missing>"}}, e.g. an unknown kind
  that must be admitted first with `domains refresh <word>`.
- Only reference entities that exist in the state summary or that earlier ops in the
  same reply CREATE.
- Property values: numbers, booleans, strings, numeric lists only.

VOCABULARY LOCK:
{lock}

Current system state:
{state}
"""

REPAIR_PROMPT = """REPAIR THE IR. Your previous output failed symbolic validation. Fix it using ONLY the
allowed vocabulary. Do not add new operations. Do not remove a refusal.

Validation errors:
{diagnostics}

Reply again with ONLY the corrected JSON object.
"""


class LLMTranslation:
    """One translator reply: raw text, parsed data, IR ops (or typed refusal)."""

    def __init__(self, sentence: str, raw: str = "", model: str = ""):
        self.sentence = sentence
        self.raw = raw
        self.model = model
        self.data: dict | None = None
        self.ops: list[Op] = []
        self.refusal: dict | None = None
        self.question: str | None = None
        self.error: str | None = None
        self.repair_attempted = False
        self.sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16] if raw else ""

    @property
    def ok(self) -> bool:
        return self.error is None and (self.ops or self.refusal or self.question is not None)


def _parse_reply(raw: str) -> dict:
    data = extract_json(raw)
    if not isinstance(data, dict):
        raise ValueError(f"reply must be a JSON object, got {type(data).__name__}")
    if "ops" in data and not isinstance(data.get("ops"), list):
        raise ValueError("'ops' must be a list")
    r = data.get("refusal")
    if r is not None and not isinstance(r, dict):
        raise ValueError("'refusal' must be an object")
    if r is not None and r.get("type") not in ("negated_command", "hypothetical", "unsupported"):
        raise ValueError(f"unknown refusal type {r.get('type')!r}")
    return data


class LLMTranslator:
    def __init__(self, backend, lock: VocabularyLock, state=None):
        self.backend = backend          # an llm.Backend (or MockBackend) with .chat()
        self.lock = lock

    # ------------------------------------------------------------------ calls
    def _messages(self, sentence: str, history: list[dict] | None = None) -> list[dict]:
        st = ""
        if self.lock is not None:
            st = self.lock.state.summary()[:1200]
        prompt = (TRANSLATOR_PROMPT
                  .replace("{lock}", self.lock.brief() if self.lock else "(none)")
                  .replace("{state}", st or "(empty system)"))
        msgs = [{"role": "system", "content": prompt}]
        for h in (history or [])[-4:]:
            msgs.append(h)
        msgs.append({"role": "user", "content": sentence})
        return msgs

    def translate(self, sentence: str, history: list[dict] | None = None) -> LLMTranslation:
        tr = LLMTranslation(sentence, model=getattr(self.backend, "model", ""))
        try:
            raw = self.backend.chat(self._messages(sentence, history), temperature=0.0)
        except Exception as e:                       # network / quota / provider error
            tr.error = f"llm_unavailable: {str(e)[:200]}"
            return tr
        tr.raw = raw
        tr.sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        try:
            data = _parse_reply(raw)
        except (ValueError, TypeError) as e:
            tr.error = f"invalid_json: {e}"
            return tr
        tr.data = data
        tr.refusal = data.get("refusal")
        tr.question = data.get("question")
        ops = []
        for d in data.get("ops", []):
            ops.append(Op.from_dict(d))
        tr.ops = ops
        return tr

    def repair(self, sentence: str, previous: LLMTranslation,
               diagnostics: list[dict]) -> LLMTranslation:
        """The ONE bounded repair attempt (I10).  Returns a fresh translation."""
        tr = LLMTranslation(sentence, model=getattr(self.backend, "model", ""))
        tr.repair_attempted = True
        diag = json.dumps({"previous_output": previous.raw[:600],
                           "validation_errors": diagnostics[:8],
                           "instruction": "Repair the IR using only the allowed vocabulary; "
                                          "do not add new operations."},
                          ensure_ascii=False, indent=1)
        msgs = self._messages(sentence) + [
            {"role": "assistant", "content": previous.raw},
            {"role": "user", "content": REPAIR_PROMPT.replace("{diagnostics}", diag)},
        ]
        try:
            raw = self.backend.chat(msgs, temperature=0.0)
        except Exception as e:
            tr.error = f"llm_unavailable (repair): {str(e)[:200]}"
            return tr
        tr.raw = raw
        tr.sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        try:
            data = _parse_reply(raw)
        except (ValueError, TypeError) as e:
            tr.error = f"invalid_json (repair): {e}"
            return tr
        tr.data = data
        tr.refusal = data.get("refusal")
        tr.question = data.get("question")
        tr.ops = [Op.from_dict(d) for d in data.get("ops", [])]
        return tr


class MockBackend:
    """Deterministic scripted backend for tests / offline demos (no network).

    ``responses`` maps a substring of the *last user message* to a JSON reply;
    the empty-string key "" is the default.  With ``flaky=True`` every call
    appends a counter to the reply, which makes LAG1 (determinism) fail —
    used to test that the gate actually refuses non-deterministic translators.
    """

    name = "mock"
    model = "nlcl-mock"

    def __init__(self, responses: dict[str, str] | None = None, flaky: bool = False):
        self.responses = dict(responses or {})
        self.flaky = flaky
        self.calls = 0

    def chat(self, messages: list[dict], temperature: float = 0.0, json_mode: bool = True) -> str:
        self.calls += 1
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        for key in sorted(self.responses, key=len, reverse=True):   # longest, deterministic
            if key and key in last_user:
                out = self.responses[key]
                if self.flaky:
                    out += f"  # call {self.calls}"
                return out
        out = self.responses.get("", '{"ops": [], "refusal": {"type": "unsupported", '
                                     '"reason": "mock backend: no scripted translation"}}')
        if self.flaky:
            out += f"  # call {self.calls}"
        return out

    def __str__(self):
        return "mock (nlcl-mock, scripted, offline)"
