"""Interoperability: export/import of NLCL state across versions."""
from __future__ import annotations

import json


class Interoperability:
    FORMAT = "nlcl-state/1"

    def export(self, state) -> dict:
        return {"format": self.FORMAT, "state": state.to_dict()}

    def export_json(self, state) -> str:
        return json.dumps(self.export(state), ensure_ascii=False, indent=2)

    def import_(self, blob: dict, state):
        if blob.get("format") != self.FORMAT:
            raise ValueError(f"unknown format {blob.get('format')!r}")
        from ..language_path.core.ir import SystemState
        st = SystemState.from_dict(blob.get("state", {}))
        return st

    def migrate(self, blob: dict, from_version: str, to_version: str) -> dict:
        if from_version != to_version:
            blob["migrated"] = f"{from_version}->{to_version}"
        return blob
