"""MoE Streamer — Layer 2's inference pipeline (v9.0 §3; Appendix A.2).

A real (small-scale) sparse Mixture-of-Experts: every token passes L
layers; each layer's router picks the top-k experts; only those experts'
weights are fetched from the tiered cache; the expert GEMMs run in numpy.
The router's logits of layer l feed the predictor that forecasts layer
l+1, whose predicted experts are prefetched while layer l computes.

The generator has smooth, learnable routing structure (a fixed linear
map of the token's hidden state plus the previous layer's mixture), so
the predictor's top-1 accuracy is a real, measurable quantity — the
A.2.7 acceptance tests run against THIS pipeline, not a mock.

Accounted latency per token (the A.2 cost model):
  * compute: top_k experts x L layers x costs.compute
  * prefetched expert (resident in VRAM/RAM because we saw it coming):
    +0 — hidden by double buffering
  * surprise fetch from VRAM/RAM: +costs.vram / +costs.ram
  * surprise fetch from NVMe hot/cold: +costs.nvme_hot / +costs.nvme_cold

A fully VRAM-resident run of the same stream gives the baseline the
acceptance test compares p99 against (<= 2x, A.2.7 `test_latency_p99`).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .prefetch_controller import PrefetchController, LatencyMetrics
from .router_predictor import RouterPredictor
from .tiered_cache import TieredExpertCache, TierCosts


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


@dataclass
class StreamerReport:
    """The A.2.5 pipeline card (JSON-shaped) shown in the Glass Box."""
    pipeline_id: str
    model_id: str
    router_predictor: dict
    cache_state: dict
    prefetch_config: dict
    latency_metrics: dict
    mode: str = "predictive"        # predictive | synchronous (A.2.8 fallback)
    tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "pipeline_id": self.pipeline_id, "model_id": self.model_id,
            "router_predictor": self.router_predictor,
            "cache_state": self.cache_state,
            "prefetch_config": self.prefetch_config,
            "latency_metrics": self.latency_metrics,
            "mode": self.mode, "tokens": self.tokens,
        }

    def lines(self) -> list[str]:
        m = self.latency_metrics
        return [
            f"brain: mode={self.mode} tokens={self.tokens} "
            f"pred_hit_rate={m['prefetch_hit_rate']:.3f} "
            f"(resident={m['resident_rate']:.3f})",
            f"  latency accounted ms (cost model): p50={m['p50_ms']} "
            f"p99={m['p99_ms']} | wall p50={m['wall_p50_ms']} "
            f"wall p99={m['wall_p99_ms']}",
            f"  nvme sync fetches: {m['nvme_sync_fetches']}",
            f"  predictor top1={self.router_predictor['top_k_accuracy']} "
            f"depth={self.router_predictor['prefetch_depth']} "
            f"samples={self.router_predictor['samples']}",
            f"  cache: vram={self.cache_state['vram_experts']} "
            f"ram={self.cache_state['ram_experts']} "
            f"pinned={self.cache_state['pinned']}",
        ]


class MoeStreamer:
    """Sparse MoE inference that streams experts from NVMe."""

    def __init__(self, cache: TieredExpertCache,
                 predictor: RouterPredictor,
                 controller: PrefetchController,
                 num_layers: int = 8, top_k: int = 2,
                 seed: int = 23):
        self.cache = cache
        self.predictor = predictor
        self.controller = controller
        self.L = num_layers
        self.k = top_k
        self.metrics = LatencyMetrics()
        rng = np.random.default_rng(seed)
        E = cache.E
        H = 64
        self.H = H
        # fixed routing structure: logits_l = A_l @ h + B_l @ prev_mix
        self.A = [rng.normal(0, 0.6, (E, H)) for _ in range(num_layers + 1)]
        self.B = [rng.normal(0, 0.6, (E, E)) for _ in range(num_layers + 1)]
        self._rng = rng
        self.model_id = "moe-sparse-stream-v1"
        self.tokens_seen = 0

    # ------------------------------------------------------------- routing
    def _route(self, layer: int, h: np.ndarray, prev_mix: np.ndarray):
        logits = self.A[layer] @ h + self.B[layer] @ prev_mix
        probs = _softmax(logits)
        top = list(np.argsort(probs)[::-1][: self.k])
        return probs, top

    # -------------------------------------------------------------- tokens
    def _token_stream(self, n_tokens: int, hot_fraction: float = 0.85,
                      vocab: int = 512):
        """Zipf-like stream: most traffic rides a hot subset of tokens, as
        real serving traces do (the reason a 15% pinned set works)."""
        ids = self._rng.integers(0, vocab, size=n_tokens)
        hot_ids = np.arange(vocab)[: max(8, vocab // 20)]
        hot_mask = self._rng.random(n_tokens) < hot_fraction
        ids = np.where(hot_mask, hot_ids[self._rng.integers(0, len(hot_ids), n_tokens)], ids)
        for t in ids:
            yield np.asarray(self._rng.normal(0, 0.8, self.H)) * 0.3 + \
                _softmax(np.zeros(self.H))[: self.H] * t  # deterministic-ish per-id

    def run(self, n_tokens: int = 512, train: bool = True) -> StreamerReport:
        """Stream `n_tokens` through the sparse MoE with predictive prefetch.

        The token's embedding IS the layer-0 input (the v3.0 review found
        the generator discarded it — metrics were identical for a zero
        stream; now the stream actually drives routing).

        With train=True the predictor learns online (it still starts
        cold, exactly as A.2 describes) and the prefetch depth adapts.
        The reported `prefetch_hit_rate` counts a hit ONLY when a routed
        expert was in the predicted set — cache residency is reported
        separately as `resident_rate`.
        """
        c = self.cache.costs
        E = self.cache.E
        prev_probs = np.full(E, 1.0 / E)
        h = np.zeros(self.H)
        for i, tok in enumerate(self._token_stream(n_tokens)):
            h = np.asarray(tok, dtype=float).reshape(self.H)  # the INPUT
            t0 = time.perf_counter()
            account = 0.0
            needed = prefetched = pred_hits = 0
            self.controller.adapt_depth(self.predictor)
            # two rolling sets: what was predicted for THIS layer (from the
            # l-1 transition) and what we predict for the NEXT one
            predicted_here: set = set()
            predicted_next: set = set()
            for l in range(self.L):
                probs, top = self._route(l, h, prev_probs)
                predicted_here = predicted_next      # made at layer l-1
                predicted_next = set()
                # teach the predictor what layer l+1 will look like — with
                # the SAME (probs, h) pairing that prediction will use
                if l + 1 < self.L:
                    _, next_top = self._route(l + 1, h, probs)
                    if train:
                        self.predictor.observe(l, probs, h, next_top)
                        self.predictor.score(l, probs, h, next_top)
                    # double buffer: while layer l computes, prefetch layer
                    # l+1's experts using head l ((probs_l,h) -> top_{l+1})
                    pred_next = self.predictor.topk(l, probs, h,
                                                    self.controller.depth)
                    predicted_next = set((l + 1, e) for e in pred_next)
                    self.controller.prefetch([(l + 1, e) for e in pred_next])
                # fetch the routed experts and run the GEMMs
                out = np.zeros(128)
                for rank, e in enumerate(top):
                    needed += 1
                    if (l, e) in predicted_here:
                        pred_hits += 1          # predicted AND routed: a hit
                    was_prefetched = self.controller.resident((l, e))
                    rec = self.cache.get(l, e, tenant=self.controller.tenant)
                    if was_prefetched:
                        prefetched += 1
                        account += 0.0                # hidden by double buffer
                    else:
                        from_tier = getattr(rec, "from_tier", rec.tier)
                        account += c.cost_of(from_tier)
                        if from_tier.startswith("nvme"):
                            self.metrics.nvme_sync_fetches += 1
                    w = rec.matrix
                    out += probs[e] * (w @ np.pad(h, (0, 128 - h.size)))
                    account += c.compute
                h = np.tanh(out[: self.H])
                prev_probs = probs
            self.controller.wait()
            wall = time.perf_counter() - t0
            self.metrics.record(account, wall, needed, prefetched,
                                pred_hits)
            self.predictor._recent_prune(self.predictor.eval_window)
            self.tokens_seen += 1
        mode = "predictive" if self.predictor.top1_accuracy() >= 0.55 \
            else "synchronous"
        return self.report(mode)

    def resident_baseline(self, n_tokens: int = 256) -> float:
        """p99 accounted latency of the SAME stream with every expert
        already in VRAM (the 'small resident model' of A.2.7)."""
        c = self.cache.costs
        E = self.cache.E
        per_token = []
        prev_probs = np.full(E, 1.0 / E)
        h = np.zeros(self.H)
        for tok in self._token_stream(n_tokens):
            account = 0.0
            for l in range(self.L):
                probs, top = self._route(l, h, prev_probs)
                for e in top:
                    account += c.compute + c.vram     # everything is resident
                h = np.tanh((self.cache._matrix_for(l, top[0]) @
                             np.pad(h, (0, 128 - h.size)))[: self.H])
                prev_probs = probs
            per_token.append(account)
        return float(np.percentile(per_token, 99))

    # -------------------------------------------------------------- report
    def report(self, mode: str = "predictive") -> StreamerReport:
        return StreamerReport(
            pipeline_id=self.controller.pipeline_id,
            model_id=self.model_id,
            router_predictor=self.predictor.report().to_dict(),
            cache_state=self.cache.state(),
            prefetch_config=self.controller.config_dict(),
            latency_metrics=self.metrics.to_dict(),
            mode=mode,
            tokens=self.tokens_seen,
        )


def build_brain(home: Path, tenant: str = "default",
               layers: int = 8, experts: int = 64,
               seed: int = 23) -> tuple[MoeStreamer, TieredExpertCache,
                                       RouterPredictor, PrefetchController]:
    """Wire the four brain components together (used by boot and tests).

    Capacities follow the A.2.5 card shares (15% / 35% / 35% / 15%)
    against layers x experts total experts.
    """
    total = layers * experts
    cache = TieredExpertCache(
        Path(home) / "brain-store", num_experts_per_layer=experts,
        num_layers=layers, vram_experts=max(8, int(total * 0.15)),
        ram_experts=max(16, int(total * 0.35)),
        nvme_hot_experts=max(16, int(total * 0.35)),
        nvme_cold_experts=max(8, int(total * 0.15)), seed=seed)
    predictor = RouterPredictor(hidden_dim=64, num_experts=experts,
                                 num_layers=layers)
    controller = PrefetchController(cache, tenant=tenant)
    streamer = MoeStreamer(cache, predictor, controller,
                           num_layers=layers, seed=seed)
    # pin the globally hottest experts for this tenant (cold-start guess:
    # layer 0's favourites — the LFU+aging policy corrects this over time)
    cache.pin_hot(tenant, [(0, e) for e in range(experts)])
    return streamer, cache, predictor, controller
