"""Auto-docs: the system documents its own current vocabulary."""
from __future__ import annotations


class AutoDocs:
    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    def render(self) -> list[str]:
        out = ["# NLCL live vocabulary", ""]
        if self.pipeline is None:
            return out + ["(no pipeline attached)"]
        v = self.pipeline.vocab
        out.append("## learned word meanings")
        for w in sorted(v.learned):
            out.append(f"- `{w}` -> {v.learned[w]}")
        out.append("")
        out.append("## modules (domains)")
        for name, m in sorted(self.pipeline.modules.items()):
            kinds = ", ".join(sorted(m.kinds)[:8]) if hasattr(m, "kinds") else ""
            out.append(f"- **{name}**: kinds: {kinds}")
        return out
