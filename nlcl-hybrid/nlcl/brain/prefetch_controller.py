"""Prefetch Controller — Countermeasure 1 (Appendix A.2.3/A.2.4).

Double-buffered prefetch: while the current layer's GEMMs compute, the
controller loads the NEXT layer's predicted experts (NVMe -> RAM -> VRAM)
in a background thread pool.  The depth of the prefetch adapts to the
predictor's rolling accuracy (top-1 / top-2 / top-3), and every fetch
accounts for the tier costs of A.2 so the latency metrics in the Glass
Box (p50/p95/p99, hit rate) are deterministic; wall-clock is measured
alongside and reported too.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LatencyMetrics:
    """p50/p95/p99 + prefetch hit rate, accounted AND wall-clock.

    `prefetch_hit_rate` is PREDICTION quality: a hit means the routed
    expert was in the predicted set for that layer (an adversarial
    predictor scores ~0).  `resident_rate` is the IO view — how often
    the routed expert was already resident (VRAM/RAM), which can stay
    high even when predictions are garbage (the v3.0 review caught the
    old metric measuring exactly this and calling it a hit rate).

    The accounted percentiles come from the A.2 COST MODEL (tier price
    table), not from a stopwatch — `accounted_basis` says so; the
    wall-clock percentiles are the measured truth alongside.
    """
    accounted_ms: list[float] = field(default_factory=list)
    wall_ms: list[float] = field(default_factory=list)
    hits: int = 0
    misses: int = 0
    pred_hits: int = 0
    nvme_sync_fetches: int = 0

    def record(self, account_ms: float, wall_s: float, needed: int,
               prefetched: int, pred_hits: int = 0) -> None:
        self.accounted_ms.append(account_ms)
        self.wall_ms.append(wall_s * 1000.0)
        self.hits += prefetched
        self.misses += (needed - prefetched)
        self.pred_hits += pred_hits

    def percentile(self, q: float, which: str = "accounted") -> float:
        arr = np.array(self.accounted_ms if which == "accounted" else self.wall_ms)
        if arr.size == 0:
            return 0.0
        return float(np.percentile(arr, q))

    def to_dict(self) -> dict:
        needed = self.hits + self.misses
        return {
            "p50_ms": round(self.percentile(50), 3),
            "p95_ms": round(self.percentile(95), 3),
            "p99_ms": round(self.percentile(99), 3),
            "accounted_basis": "a2-cost-model",
            "wall_p50_ms": round(self.percentile(50, "wall"), 3),
            "wall_p99_ms": round(self.percentile(99, "wall"), 3),
            "prefetch_hit_rate": (self.pred_hits / needed) if needed else 0.0,
            "resident_rate": (self.hits / needed) if needed else 0.0,
            "nvme_sync_fetches": self.nvme_sync_fetches,
        }

    def prefetch_hit_rate(self) -> float:
        """Prediction quality: routed experts that were PREDICTED."""
        needed = self.hits + self.misses
        return self.pred_hits / needed if needed else 0.0

    def resident_rate(self) -> float:
        """IO view: routed experts already resident when fetched."""
        needed = self.hits + self.misses
        return self.hits / needed if needed else 0.0


class PrefetchController:
    """The double-buffered, adaptive-depth prefetcher of A.2.

    `prefetch(coords)` issues background loads for the next step while the
    caller computes the current one (double buffering).  `wait()` drains
    the pool so a step never runs ahead of its own prefetch.
    """

    def __init__(self, cache, tenant: str = "default", workers: int = 4,
                 timeout_s: float = 5.0):
        self.cache = cache
        self.tenant = tenant
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.timeout_s = timeout_s
        self.depth = 3                      # cold start: prefetch top-3
        self._pending: set = set()
        self._lock = threading.Lock()
        self.pipeline_id = str(uuid.uuid4())

    def adapt_depth(self, predictor) -> None:
        """A.2.4 adaptive depth, driven by the predictor's rolling top-1."""
        self.depth = int(predictor.recommended_depth())

    def prefetch(self, coords) -> int:
        """Issue background fetches; returns how many were queued."""
        queued = 0
        for c in coords:
            with self._lock:
                if c in self._pending:
                    continue
                self._pending.add(c)
            queued += 1
            self.pool.submit(self._fetch, c)
        return queued

    def _fetch(self, coord) -> None:
        try:
            self.cache.get(coord[0], coord[1], tenant=self.tenant, touch=False)
        finally:
            with self._lock:
                self._pending.discard(coord)

    def resident(self, coord) -> bool:
        """Is the expert already resident (VRAM or RAM) for this tenant?"""
        tm = self.cache._tenant_map(self.tenant)
        rec = tm.get(coord)
        return rec is not None and rec.matrix is not None

    def wait(self) -> None:
        """Drain outstanding prefetches (bounded by timeout — fail-safe)."""
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            with self._lock:
                if not self._pending:
                    return
            time.sleep(0.002)

    def close(self) -> None:
        self.wait()
        self.pool.shutdown(wait=True)

    def config_dict(self) -> dict:
        return {
            "depth": "adaptive",
            "current_depth": self.depth,
            "async_io": "thread_pool" ,
            "double_buffered": True,
            "pipeline_id": self.pipeline_id,
        }
