"""Regenerate tests/fixtures/sample_ir.json from a real corpus context."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from nlcl.runtime import Session  # noqa: E402

OUT = Path(__file__).resolve().parent / "sample_ir.json"


def main() -> int:
    s = Session("fixture", backend="off")
    s.interactive, s.auto_yes = False, True
    for ln in ("add an esp32 called board",
               "add a temperature sensor called temp to board",
               "create a python dashboard called monitor",
               "connect temp to monitor via http sending temperature every 2 seconds"):
        s.handle(ln)
    OUT.write_text(s.state.to_json(indent=1), encoding="utf-8")
    print(f"wrote {OUT}  entities={list(s.state.entities)} links={len(s.state.links)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
