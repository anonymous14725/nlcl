"""Hybrid metrics (v5.3): routing rate, translation success, distillation.

Persisted per session home (``hybrid_metrics.json``) so `:hybrid stats` and
`:llm status` report live rates.  The Goal Formulator of the Evolution Plane
reads the same numbers: a routing rate that keeps growing (or a translation
success rate that keeps falling) becomes a goal to improve the rule core or
the distillation pipeline.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class HybridMetrics:
    FIELDS = ("sentences", "rule_confident", "routed", "offline_refusals",
              "translated", "repairs", "irreparable", "executed", "gate_refusals",
              "non_deterministic", "distilled", "refusals")

    def __init__(self, home: Path | str | None):
        self.home = Path(home) if home else None
        self.counts = {f: 0 for f in self.FIELDS}
        self.counts["gate_refusals"] = {}          # per-LAG-gate dict
        self._load()

    def bump(self, field: str, gate: str | None = None) -> None:
        if gate is not None:
            self.counts.setdefault("gate_refusals", {}).setdefault(gate, 0)
            self.counts["gate_refusals"][gate] += 1
        else:
            self.counts[field] = self.counts.get(field, 0) + 1

    def gate_refused(self, gate: str) -> None:
        self.bump("gate_refusals", gate)

    # ---- persistence ---------------------------------------------------
    @property
    def path(self) -> Path | None:
        return (self.home / "hybrid_metrics.json") if self.home else None

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for k, v in data.items():
                self.counts[k] = v
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.counts, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
        except OSError:
            pass

    # ---- views -----------------------------------------------------------
    def rates(self) -> dict:
        s = self.counts.get("sentences", 0) or 1
        routed = self.counts.get("routed", 0)
        translated = self.counts.get("translated", 0)
        executed = self.counts.get("executed", 0)
        return {
            "sentences": self.counts.get("sentences", 0),
            "routing_rate": round(routed / s, 4),
            "translation_success_rate": round((executed / translated) if translated else 0.0, 4),
            "routed": routed, "translated": translated, "executed": executed,
        }

    def stats(self) -> list[str]:
        r = self.rates()
        lines = [f"  hybrid layer (since first use; {time.strftime('%Y-%m-%d')}):"]
        lines.append(f"    sentences seen:      {r['sentences']}")
        lines.append(f"    routed to LLM:       {r['routed']}  (routing rate {r['routing_rate']:.2%})")
        lines.append(f"    translated:          {r['translated']}")
        lines.append(f"    executed:            {r['executed']}  "
                      f"(translation success rate {r['translation_success_rate']:.2%})")
        lines.append(f"    honest refusals:     {self.counts.get('refusals', 0)} "
                      f"(offline {self.counts.get('offline_refusals', 0)})")
        lines.append(f"    repairs: {self.counts.get('repairs', 0)}  "
                      f"irreparable: {self.counts.get('irreparable', 0)}  "
                      f"non-deterministic: {self.counts.get('non_deterministic', 0)}")
        g = self.counts.get("gate_refusals", {})
        if g:
            lines.append("    gate refusals: " + ", ".join(f"{k}={v}" for k, v in sorted(g.items())))
        lines.append(f"    distilled:           {self.counts.get('distilled', 0)}")
        return lines
