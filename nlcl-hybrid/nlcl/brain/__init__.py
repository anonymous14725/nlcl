"""Layer 2 — The Trillion-Parameter Brain (v9.0 §3, Layer 2; Appendix A.2).

A sparse Mixture-of-Experts semantic core whose experts mostly live on
NVMe and stream into VRAM on demand.  Only the hot ~15% of experts are
pinned in VRAM; a small MLP "router predictor" forecasts the NEXT layer's
expert selection while the current layer is still computing, and a
double-buffered prefetch controller hides the disk latency.

Everything here runs on top of numpy with *no* torch dependency: the
experts are real weight matrices, the router is a real router, the
predictor is a real MLP trained online (SGD, cross-entropy), and the
tiers are real storage (in-process VRAM/RAM dicts + .npy files on disk
for the NVMe tiers).  The accounted cost model is the one specified by
Appendix A.2 (per-tier fetch costs); wall-clock is measured alongside
it and both are reported to the Glass Box.

Exports:
  RouterPredictor      — the <=10 MB surrogate that predicts layer n+1
  TieredExpertCache    — VRAM -> RAM -> NVMe-hot -> NVMe-cold, LFU+aging
  PrefetchController   — adaptive-depth, double-buffered prefetch
  MoeStreamer          — the inference pipeline (router -> GEMM)
  SemanticMemory       — vector memory for descriptors/drivers/docs
"""
from __future__ import annotations

from .router_predictor import RouterPredictor, PredictorReport
from .tiered_cache import TieredExpertCache, TierCosts, ExpertRecord
from .prefetch_controller import PrefetchController, LatencyMetrics
from .moe_streamer import MoeStreamer, StreamerReport, build_brain
from .semantic_memory import SemanticMemory

__all__ = [
    "RouterPredictor", "PredictorReport",
    "TieredExpertCache", "TierCosts", "ExpertRecord",
    "PrefetchController", "LatencyMetrics",
    "MoeStreamer", "StreamerReport", "build_brain",
    "SemanticMemory",
]
