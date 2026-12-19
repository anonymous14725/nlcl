"""CI/CD integration: pipeline contract for the repo's own gates."""
from __future__ import annotations

STAGES = ["build-rust", "test-rust", "build-py", "test-py", "integration", "package"]


class CiCdIntegration:
    def __init__(self):
        self.results: dict[str, bool] = {}

    def record(self, stage: str, ok: bool) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
        self.results[stage] = ok

    def gate(self) -> tuple[bool, str]:
        missing = [s for s in STAGES if s not in self.results]
        failed = [s for s in STAGES if self.results.get(s) is False]
        if failed:
            return False, f"failed stages: {', '.join(failed)}"
        if missing:
            return False, f"missing stages: {', '.join(missing)}"
        return True, "all pipeline stages green"

    def badge(self) -> str:
        ok, _ = self.gate()
        return "passing" if ok else "failing"
