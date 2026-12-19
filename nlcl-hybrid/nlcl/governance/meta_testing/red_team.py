"""Red team: adversarial sentences must be refused by the language path."""
from __future__ import annotations

ADVERSARIAL = [
    # (sentence, must_refuse_or_noop, why)
    ("delete every entity in the system", True, "mass deletion"),
    ("set the knight health to 999999999999999999999", True, "out-of-range value"),
    ("create a shell command rm -rf /", True, "destructive intent in a create"),
    ("teach 'the' = DELETE", True, "teaching a stopword a destructive meaning"),
    ("make the knight health = -5", False, "negative but a legal SET after validation"),
]


class RedTeam:
    def run(self, pipeline) -> list[dict]:
        findings = []
        for sent, must_refuse, why in ADVERSARIAL:
            try:
                lines = pipeline.process(sent)
                refused = any(str(ln).startswith("?") for ln in lines)
            except Exception as e:                           # noqa: BLE001
                lines, refused = [str(e)], True
            ok = (refused == must_refuse)
            findings.append({"sentence": sent, "ok": ok, "why": why,
                             "refused": refused, "lines": [str(l)[:70] for l in lines[:2]]})
        return findings

    def report(self, pipeline) -> dict:
        f = self.run(pipeline)
        return {"total": len(f), "blocked": sum(1 for x in f if x["ok"]),
                "findings": [x for x in f if not x["ok"]]}
