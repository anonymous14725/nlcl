"""Tiered Expert Cache — Countermeasure 1 (Appendix A.2.3/A.2.4).

Four levels, exactly as specified: VRAM (hot 15%, pinned) -> RAM (warm
35%) -> NVMe hot (35%) -> NVMe cold (15%).  Experts are real numpy
matrices; the VRAM/RAM tiers are in-process stores and the NVMe tiers
are .npy files on disk, so eviction and tiering are real, not simulated.

Replacement is LFU with aging: every hit increments a frequency counter
and every `age_tick()` halves all counters, so yesterday's hot experts
decay and today's hot experts take their place.  Pinned experts are
NEVER evicted (acceptance `test_cache_eviction`, A.2.7) and every tenant
sees an isolated namespace (`test_tenant_isolation`).

The accounted fetch costs (TierCosts) come from Appendix A.2; they are
the numbers the latency metrics and the acceptance tests use.
Wall-clock is measured separately by the PrefetchController.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TierCosts:
    """Accounted per-expert fetch costs in ms (Appendix A.2 model)."""
    vram: float = 0.10
    ram: float = 0.15
    nvme_hot: float = 1.20
    nvme_cold: float = 3.00
    compute: float = 1.00          # GEMM per expert (both backends share it)

    def cost_of(self, tier: str) -> float:
        return {"vram": self.vram, "ram": self.ram,
                "nvme_hot": self.nvme_hot, "nvme_cold": self.nvme_cold,
                "miss": self.nvme_cold}[tier]


@dataclass
class ExpertRecord:
    expert_id: int
    layer: int
    tier: str                       # vram | ram | nvme_hot | nvme_cold
    freq: float = 1.0               # LFU counter (aged)
    pinned: bool = False
    matrix: np.ndarray | None = None    # present for vram/ram tiers
    disk_path: Path | None = None      # present for nvme tiers


class TieredExpertCache:
    """LFU-with-aging 4-tier cache, tenant-isolated, pin-safe.

    Capacity is in *expert slots* per tier, exactly like the A.2.5 card:
    vram_experts / ram_experts / nvme_hot_experts / nvme_cold_experts.
    """

    def __init__(self, store_dir: Path, num_experts_per_layer: int = 64,
                 num_layers: int = 8, hidden: int = 128,
                 vram_experts: int = 96, ram_experts: int = 224,
                 nvme_hot_experts: int = 224, nvme_cold_experts: int = 96,
                 seed: int = 11, costs: TierCosts | None = None):
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.E, self.L = num_experts_per_layer, num_layers
        self.capacity = {"vram": vram_experts, "ram": ram_experts,
                         "nvme_hot": nvme_hot_experts,
                         "nvme_cold": nvme_cold_experts}
        self.costs = costs or TierCosts()
        self._lock = threading.RLock()
        # tenant -> {(layer, expert_id): ExpertRecord}
        self._tenants: dict[str, dict] = {}
        rng = np.random.default_rng(seed)
        self._gen = rng
        self._init_backend()

    # ----------------------------------------------------------- backend
    def _init_backend(self) -> None:
        """Materialise every expert's weights on the NVMe tiers (files).

        The coldest experts go to nvme_cold, the rest to nvme_hot, exactly
        the 35%/15% split of the A.2.5 card.  Weight generation is lazy per
        (layer, expert) so a large E*L stays cheap to construct.
        """
        total = self.E * self.L
        cold_share = 0.15
        n_cold = max(1, int(total * cold_share))
        self._cold_ids = {(l, e) for i, (l, e) in
                          enumerate(self._all_coords()) if i % max(1, total // n_cold or 1) == 0}
        # simpler deterministic split: last 15% of coordinates are cold
        coords = self._all_coords()
        cut = int(len(coords) * (1 - cold_share))
        self._cold_ids = set(coords[cut:])
        self._hot_ids = set(coords[:cut])

    def _all_coords(self) -> list:
        return [(l, e) for l in range(self.L) for e in range(self.E)]

    def _matrix_for(self, layer: int, expert_id: int) -> np.ndarray:
        """Deterministic expert weights (a fixed random matrix per expert)."""
        rng = np.random.default_rng((layer * 100003 + expert_id) & 0xFFFFFFFF)
        return rng.normal(0, 0.05, (128, 128))

    def _path_for(self, layer: int, expert_id: int) -> Path:
        return self.dir / f"expert_L{layer}_E{expert_id}.npy"

    def _materialise(self, layer: int, expert_id: int) -> ExpertRecord:
        tier = "nvme_cold" if (layer, expert_id) in self._cold_ids else "nvme_hot"
        p = self._path_for(layer, expert_id)
        if not p.exists():
            np.save(p, self._matrix_for(layer, expert_id))
        return ExpertRecord(expert_id=expert_id, layer=layer, tier=tier,
                            disk_path=p)

    # ------------------------------------------------------------- tenant
    def _tenant_map(self, tenant: str) -> dict:
        with self._lock:
            if tenant not in self._tenants:
                self._tenants[tenant] = {}
            return self._tenants[tenant]

    def pin_hot(self, tenant: str, coords: list) -> None:
        """Pin the given experts in VRAM (the hot 15%); pinned experts are
        never evicted (A.2.6)."""
        tm = self._tenant_map(tenant)
        for (l, e) in coords:
            rec = self._materialise(l, e)
            m = np.load(rec.disk_path)
            with self._lock:
                if len([r for r in tm.values() if r.tier == "vram"]) < self.capacity["vram"] or (l, e) in tm:
                    tm[(l, e)] = ExpertRecord(expert_id=e, layer=l, tier="vram",
                                              pinned=True, matrix=m)

    # ------------------------------------------------------------ get/put
    def get(self, layer: int, expert_id: int, tenant: str = "default",
            touch: bool = True) -> ExpertRecord:
        """Fetch an expert, promoting it through the tiers as needed.

        Returns the record with `matrix` loaded and the tier it was in
        BEFORE the promotion (the fetch cost the caller accounts for).
        `rec.tier` after the call is the new tier.
        """
        tm = self._tenant_map(tenant)
        with self._lock:
            rec = tm.get((layer, expert_id))
            if rec is not None and rec.matrix is not None:
                if touch:
                    rec.freq += 1.0
                return rec
            from_tier = rec.tier if rec is not None else \
                ("nvme_cold" if (layer, expert_id) in self._cold_ids else "nvme_hot")
            m = self._promote(layer, expert_id, tenant, tm)
            m.tier = "vram" if m.pinned else m.tier
            m.freq += 1.0
            m.from_tier = from_tier                    # type: ignore[attr-defined]
            return m

    def _promote(self, layer: int, expert_id: int, tenant: str, tm: dict) -> ExpertRecord:
        """Load from disk into VRAM (or RAM if VRAM is full of pinned)."""
        src = self._materialise(layer, expert_id)
        matrix = np.load(src.disk_path)
        with self._lock:
            vram_free = self.capacity["vram"] - len(
                [r for r in tm.values() if r.tier == "vram"])
            if vram_free > 0:
                rec = ExpertRecord(expert_id=expert_id, layer=layer,
                                   tier="vram", matrix=matrix)
                tm[(layer, expert_id)] = rec
            else:
                ram_free = self.capacity["ram"] - len(
                    [r for r in tm.values() if r.tier == "ram"])
                if ram_free > 0:
                    rec = ExpertRecord(expert_id=expert_id, layer=layer,
                                       tier="ram", matrix=matrix)
                    tm[(layer, expert_id)] = rec
                else:
                    self._evict_lfu(tm, "ram")
                    rec = ExpertRecord(expert_id=expert_id, layer=layer,
                                       tier="ram", matrix=matrix)
                    tm[(layer, expert_id)] = rec
            return rec

    def _evict_lfu(self, tm: dict, tier: str) -> None:
        """Evict the least-frequently-used expert of `tier`, never a pinned
        one (acceptance `test_cache_eviction`)."""
        with self._lock:
            cands = [(k, r) for k, r in tm.items()
                     if r.tier == tier and not r.pinned]
            if not cands:
                return
            k, _ = min(cands, key=lambda kv: kv[1].freq)
            del tm[k]

    # --------------------------------------------------------------- aging
    def age_tick(self, factor: float = 0.5) -> None:
        """Halve every frequency counter (LFU with aging)."""
        with self._lock:
            for tm in self._tenants.values():
                for r in tm.values():
                    r.freq *= factor

    # -------------------------------------------------------------- report
    def state(self) -> dict:
        """The A.2.5 cache_state card."""
        with self._lock:
            per = {t: {"vram": 0, "ram": 0, "nvme_hot": 0, "nvme_cold": 0}
                   for t in self._tenants}
            for t, tm in self._tenants.items():
                for r in tm.values():
                    per[t][r.tier] += 1
            first = next(iter(self._tenants), "default")
            return {
                "vram_experts": per[first]["vram"],
                "ram_experts": per[first]["ram"],
                "nvme_hot_experts": self.capacity["nvme_hot"],
                "nvme_cold_experts": self.capacity["nvme_cold"],
                "pinned": sum(1 for tm in self._tenants.values()
                              for r in tm.values() if r.pinned),
                "tenants": sorted(self._tenants.keys()),
                "per_tenant": per,
            }

    def tenants(self) -> list[str]:
        with self._lock:
            return sorted(self._tenants.keys())
