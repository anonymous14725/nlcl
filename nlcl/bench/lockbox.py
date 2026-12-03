"""Lockbox for the benchmark's test split.

The reported benchmark number must stay a HELD-OUT measurement:

* the autopilot gates on development data only - `nlcl/autopilot.py: core_rows()`
  refuses split='test' with a clear error;
* the test sentences themselves are pinned by a digest (bench/lockbox.txt).
  `python -m nlcl.bench` verifies it before every run and refuses to report if
  the split was edited after pinning, so nobody can quietly rewrite the
  held-out sentences until the numbers look good.

Workflow:
    python -m nlcl.bench                 # verifies the lockbox, then runs
    python -m nlcl.bench lockbox         # (re)pins the digest - only when a
                                          # corpus change is INTENTIONAL, and
                                          # say so in the report afterwards
"""
import hashlib
import json
from pathlib import Path

PINNED_FILE = Path(__file__).resolve().parents[2] / "bench" / "lockbox.txt"


def test_rows(examples) -> list:
    return sorted((e.id, e.text, e.intent, tuple(e.gold), bool(e.valid))
                  for e in examples if e.split == "test")


def test_digest(examples=None) -> str:
    """sha256 over the identity of every held-out test sentence."""
    if examples is None:
        from ..learn import load_corpus
        examples = load_corpus()
    rows = test_rows(examples)
    payload = json.dumps(rows, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pinned_digest() -> str:
    """The digest recorded in bench/lockbox.txt ('' when not pinned)."""
    if not PINNED_FILE.exists():
        return ""
    first = PINNED_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    return first.split()[0] if first else ""


def check(examples=None, log=print) -> str:
    """Called by the bench before scoring. Returns the live digest.

    Raises RuntimeError on a mismatch (edited test split), logs a note when
    no digest is pinned yet (e.g. package install without the repo folder).
    """
    live = test_digest(examples)
    pinned = pinned_digest()
    if not pinned:
        log(f"[lockbox] NOTE: no pinned digest at {PINNED_FILE}; "
            "pin it with `python -m nlcl.bench lockbox` so later edits become visible")
    elif pinned != live:
        raise RuntimeError(
            f"[lockbox] the held-out test split changed (sha256 {live[:12]}.. != pinned {pinned[:12]}..).\n"
            "Results would NOT be comparable to earlier reports. If the change is intentional, "
            "re-pin with `python -m nlcl.bench lockbox` and state the change in the report; "
            "otherwise restore the corpus first.")
    return live


def pin(examples=None) -> str:
    """(Re)writes bench/lockbox.txt with the digest of the current test split."""
    live = test_digest(examples)
    PINNED_FILE.parent.mkdir(parents=True, exist_ok=True)
    PINNED_FILE.write_text(f"{live}\nsha256 of the corpus test split (nlcl/bench/lockbox.py). "
                           f"Checked by `python -m nlcl.bench` on every run.\n"
                           f"Re-pin ONLY for intentional corpus changes, and say so in the report.\n",
                           encoding="utf-8")
    return live
