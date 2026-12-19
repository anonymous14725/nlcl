"""Health probe on boot: one real sentence must pass the whole language path."""
from __future__ import annotations

PROBE_SENTENCES = [
    "create a game knight called probe with 5 health",   # must create
    "is the knight on?",                                  # must answer read-only
    "never delete the knight",                            # must refuse
]


def probe_language_path(pipeline) -> bool:
    """Run the three probe sentences; each must behave as its family demands."""
    try:
        lines = pipeline.process(PROBE_SENTENCES[0])
        if not any("created" in str(ln) for ln in lines):
            return False
        before = len(pipeline.state.entities)
        lines = pipeline.process(PROBE_SENTENCES[1])
        if not lines or len(pipeline.state.entities) != before:
            return False                                  # a query must never mutate
        lines = pipeline.process(PROBE_SENTENCES[2])
        if not any(str(ln).startswith("?") for ln in lines):
            return False                                  # a negation must refuse
        return True
    except Exception:                                      # noqa: BLE001
        return False


def probe_kernel(lifecycle, health) -> bool:
    try:
        lifecycle.probe()
        health.probe()
        return True
    except Exception:                                      # noqa: BLE001
        return False
