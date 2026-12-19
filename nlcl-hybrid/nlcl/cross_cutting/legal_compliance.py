"""Legal compliance: audit-retrievability and deletion rights (policy stubs)."""
from __future__ import annotations


class LegalCompliance:
    def __init__(self):
        self.retention_days = 365
        self.subject_rights = ["access", "erasure", "portability"]

    def audit_retrievable(self, chain_len: int) -> bool:
        """Every admission must be reconstructable: chain length > 0 and replayable."""
        return chain_len > 0

    def erase_subject_data(self, home, subject: str) -> list[str]:
        """Erase one subject's sentences from mutable ledgers (not the audit chain)."""
        from pathlib import Path
        removed = []
        home = Path(home) if home else None
        if not home or not home.exists():
            return removed
        for p in home.glob("*.jsonl"):
            if p.name == "audit.jsonl":
                continue
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
                keep = [ln for ln in lines if subject not in ln]
                if len(keep) != len(lines):
                    p.write_text("\n".join(keep) + "\n", encoding="utf-8")
                    removed.append(p.name)
            except OSError:
                continue
        return removed
