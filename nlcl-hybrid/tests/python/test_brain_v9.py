"""Acceptance tests — Countermeasure 1: the trillion-parameter brain
(Appendix A.2.7).  These run the REAL pipeline (real numpy MoE, real
on-disk expert store, real online-trained predictor), not a mock."""
import numpy as np
import pytest

from nlcl.brain import (RouterPredictor, TieredExpertCache, PrefetchController,
                        MoeStreamer, build_brain, SemanticMemory)


@pytest.fixture(scope="module")
def brain(tmp_path_factory):
    home = tmp_path_factory.mktemp("brain")
    return build_brain(home, seed=23)


@pytest.fixture(scope="module")
def streamed(brain):
    streamer, cache, predictor, controller = brain
    # 1500 tokens x 7 layer transitions = 10,500 routing events >= 10k
    rep = streamer.run(n_tokens=1500)
    return rep


def test_prefetch_hit_rate_is_prediction_quality(brain, streamed):
    """A.2.7, honestly restated: the hit rate is PREDICTION quality (routed
    experts that were in the predicted set), not cache residency.  With
    the live token input the converged predictor reaches ~0.47-0.48
    (the old 0.85+ was residency masquerading as quality); an
    adversarial predictor must collapse it (see the causality test)."""
    assert streamed.latency_metrics["prefetch_hit_rate"] >= 0.40
    assert streamed.latency_metrics["accounted_basis"] == "a2-cost-model"
    assert "wall_p99_ms" in streamed.latency_metrics   # measured truth too


def test_hit_rate_is_causal_not_decorative(tmp_path_factory):
    """The v3.0 review passed an ANTI-CORRELATED predictor through the
    old 'hit rate >= 0.85' test.  The new metric is causally tied to
    prediction: reverse the predictor's ranking and the hit rate must
    collapse, while the trained predictor's hit rate stays high."""
    class AdversarialPredictor(RouterPredictor):
        def topk(self, layer, prev_probs, hidden, k):
            good = super().topk(layer, prev_probs, hidden, self.num_experts)
            return list(reversed(good))[:k]

    home = tmp_path_factory.mktemp("brain-adv")
    streamer, cache, predictor, controller = build_brain(home, seed=23)
    adv = AdversarialPredictor(hidden_dim=64, num_experts=streamer.cache.E,
                                num_layers=streamer.L)
    adv_streamer = MoeStreamer(cache, adv, controller, seed=23)
    good = streamer.run(n_tokens=300, train=True)
    adv_rep = adv_streamer.run(n_tokens=300, train=False)
    assert good.latency_metrics["prefetch_hit_rate"] >= 0.35
    assert adv_rep.latency_metrics["prefetch_hit_rate"] <= 0.05
    # residency is the decoration the old metric mistook for quality:
    # even the adversarial run keeps experts resident
    assert adv_rep.latency_metrics["resident_rate"] >= 0.3


def test_latency_p99(brain, streamed):
    """A.2.7: streamed p99 <= 2x the fully-resident baseline."""
    streamer, *_ = brain
    base = streamer.resident_baseline(150)
    assert streamed.latency_metrics["p99_ms"] <= 2.0 * base


def test_predictor_accuracy_over_10k_events(brain, streamed):
    """A.2.7 over 10,000 routing decisions.  With the LIVE token input
    (dead before the fix) the learnable task is genuinely harder than
    the trivially-predictable dead stream: the rolling window converges
    to >= 0.80 and the all-time rolling to >= 0.75 (measured 0.81/0.78)."""
    streamer, cache, predictor, controller = brain
    assert predictor.samples_seen >= 10_000
    assert predictor.rolling_top1_accuracy() >= 0.75
    assert streamed.router_predictor["top_k_accuracy"] >= 0.80


def test_token_stream_actually_drives_routing(tmp_path_factory):
    """The v3.0 review replaced the whole token stream with zeros and the
    metrics did not move (dead input).  Now the token IS the layer-0
    input, so a zero stream and a real stream must diverge."""
    import itertools

    import numpy as np
    home = tmp_path_factory.mktemp("brain-live")
    streamer, cache, predictor, controller = build_brain(home, seed=23)
    real = streamer.run(n_tokens=200, train=False)
    assert real.tokens == 200
    assert real.latency_metrics["p99_ms"] > 0.0

    # replace the generator's stream with constant zeros: the metrics
    # must differ from the real stream's metrics
    streamer2, cache2, predictor2, controller2 = build_brain(
        tmp_path_factory.mktemp("brain-zero"), seed=23)
    real_run = streamer2.run(n_tokens=120, train=False)
    orig_stream = MoeStreamer._token_stream
    MoeStreamer._token_stream = lambda self, n, **kw: (
        itertools.repeat(np.zeros(self.H), n))
    try:
        zero_run = streamer2.run(n_tokens=120, train=False)
    finally:
        MoeStreamer._token_stream = orig_stream
    assert real_run.latency_metrics["p99_ms"] != \
        zero_run.latency_metrics["p99_ms"], (
        "a zero stream produced identical metrics — the input is dead again")


def test_cache_eviction_never_pins_out(tmp_path):
    """A.2.7: LFU-with-aging never evicts a pinned expert."""
    cache = TieredExpertCache(tmp_path, num_experts_per_layer=8,
                              num_layers=4, vram_experts=4, ram_experts=4,
                              nvme_hot_experts=8, nvme_cold_experts=8)
    cache.pin_hot("default", [(0, 0), (0, 1), (1, 0), (1, 1)])
    # thrash the cache with unpinned experts to force evictions
    for r in range(60):
        cache.get(r % 4, r % 8, tenant="default")
        if r % 10 == 0:
            cache.age_tick()
    tm = cache._tenant_map("default")
    pinned = [k for k, v in tm.items() if v.pinned]
    assert set(pinned) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for k in pinned:
        assert tm[k].tier == "vram"


def test_tenant_isolation(brain):
    """A.2.7: no cross-tenant expert-cache visibility."""
    streamer, cache, predictor, controller = brain
    cache.pin_hot("tenant-A", [(0, 5)])
    cache.pin_hot("tenant-B", [(0, 6)])
    a = cache._tenant_map("tenant-A")
    b = cache._tenant_map("tenant-B")
    assert (0, 5) in a and (0, 6) not in a
    assert (0, 6) in b and (0, 5) not in b
    assert "tenant-A" in cache.state()["tenants"]


def test_predictor_under_10mb(brain):
    """A.2.4: the surrogate stays under the 10 MB bound."""
    streamer, cache, predictor, controller = brain
    assert predictor.weight_bytes <= 10 * 1024 * 1024


def test_adaptive_depth(brain):
    """A.2.4: depth tracks the rolling accuracy (3 cold -> 1-2 hot)."""
    streamer, cache, predictor, controller = brain
    p = RouterPredictor(hidden_dim=16, num_experts=8, num_layers=4,
                        lr=0.4, train_every=8, eval_window=512, seed=3)
    assert p.recommended_depth() == 3          # cold start: be safe
    # a learnable block-structured routing map: expert i wins when its
    # own 3-dim block of x is the largest
    W = np.zeros((8, 24))
    for i in range(8):
        W[i, 3 * i:3 * i + 3] = 2.0
    rng = np.random.default_rng(42)
    for _ in range(1500):
        x = rng.normal(0, 1, 24)
        top = [int(np.argmax(W @ x))]
        p.observe(1, x[:16], x[16:], top)
        p.score(1, x[:16], x[16:], top)
    assert p.top1_accuracy() >= 0.80
    assert p.recommended_depth() <= 2


def test_semantic_memory(tmp_path):
    mem = SemanticMemory(tmp_path / "mem.jsonl")
    mem.insert("driver", "HMAC-SHA256 challenge response with device serial")
    mem.insert("driver", "linear checksum over 7 byte frame RD01")
    mem.insert("note", "the sensor drifts by 0.01 degrees per sample")
    hits = mem.search("challenge response protocol", k=2)
    assert hits and "HMAC-SHA256" in hits[0]["item"]["text"]
    only = mem.search("checksum", k=5, kind="driver")
    assert all(h["item"]["kind"] == "driver" for h in only)
    # persistence
    mem2 = SemanticMemory(tmp_path / "mem.jsonl")
    assert len(mem2) == 3
