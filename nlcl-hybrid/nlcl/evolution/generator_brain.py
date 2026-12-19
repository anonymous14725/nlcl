"""Generator Brain: LLM backends with a deterministic offline fallback.

v6.0 §8.2 (backend management: fallback chain, cost, prompt registry) is
realised by reusing the vendored v5.3 llm module (groq/gemini/openrouter/
ollama + mock) plus this orchestrator that never lets a missing backend
block evolution: the offline generator is deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Generation:
    text: str
    backend: str
    sha: str = ""
    raw: str = ""


class GeneratorBrain:
    """Chooses a backend (explicit > autodetect > offline templates)."""

    def __init__(self, backends: list | None = None):
        self.backends = list(backends or [])
        self.used: list[str] = []
        self.calls = 0
        self.failures = 0

    def add_backend(self, backend) -> None:
        self.backends.append(backend)

    def available(self) -> list[str]:
        return [getattr(b, "name", f"backend-{i}") for i, b in enumerate(self.backends)]

    def generate(self, prompt: str, context: dict | None = None) -> Generation:
        self.calls += 1
        for b in self.backends:
            try:
                reply = b.chat([{"role": "user", "content": prompt}])
                name = getattr(b, "name", "llm")
                self.used.append(name)
                import hashlib
                return Generation(str(reply), name,
                                  hashlib.sha256(str(reply).encode()).hexdigest()[:16],
                                  str(reply))
            except Exception as e:                          # noqa: BLE001
                self.failures += 1
                continue
        return self._offline(prompt, context or {})

    def _offline(self, prompt: str, context: dict) -> Generation:
        """Deterministic offline generation: proposal templates keyed on the
        goal kind (validated by gates afterwards; never executed blind)."""
        kind = context.get("kind", "generic")
        templates = {
            "silent_error": "propose a gate refinement that refuses family '{family}' with reason",
            "coverage_gap": "propose a vocabulary entry for word '{word}' mapped to token SET",
            "failure_ledger": "propose a must-not-execute guard for sentence '{sentence}'",
            "generic": "propose a small, reversible improvement with a measurable utility delta",
        }
        text = templates.get(kind, templates["generic"]).format(**{k: v for k, v in context.items()
                                                                  if isinstance(v, str)})
        self.used.append("offline")
        return Generation(text, "offline", sha="", raw="")
