"""Fallback determinism sentinel (five-seed pinning, mirrors the Rust core)."""
from __future__ import annotations


class DeterminismSentinelPy:
    @staticmethod
    def check(callback) -> dict:
        seeds = [0, 1, 2, 3, 4]
        results = {s: str(callback(s)) for s in seeds}
        canonical = results[seeds[0]]
        divergent = [s for s in seeds[1:] if results[s] != canonical]
        return {"seeds_checked": len(seeds), "identical": not divergent,
                "divergent_seeds": divergent, "canonical_hash": canonical}
