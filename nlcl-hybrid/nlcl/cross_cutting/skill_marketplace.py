"""Skill marketplace: export/import admitted skills as shareable bundles."""
from __future__ import annotations

import json


class SkillMarketplace:
    FORMAT = "nlcl-skill/1"

    def __init__(self, skill_bank=None):
        self.bank = skill_bank

    def export_bundle(self) -> dict:
        skills = self.bank.skills() if self.bank else []
        return {"format": self.FORMAT, "skills": skills}

    def export_json(self) -> str:
        return json.dumps(self.export_bundle(), ensure_ascii=False, indent=2)

    def import_bundle(self, bundle: dict, governance) -> tuple[int, int]:
        """Imported skills are NOT trusted: each re-enters through governance."""
        if bundle.get("format") != self.FORMAT:
            raise ValueError("unknown bundle format")
        admitted = rejected = 0
        for s in bundle.get("skills", []):
            d = governance.request_admission({
                "candidate_id": f"import:{s.get('word', s.get('kind', '?'))}",
                "kind": "distillation", "digest": str(s.get("digest", "imported")),
                "payload": s.get("payload", s)})
            if d.passed and self.bank is not None:
                self.bank.add(s)
                admitted += 1
            else:
                rejected += 1
        return admitted, rejected
