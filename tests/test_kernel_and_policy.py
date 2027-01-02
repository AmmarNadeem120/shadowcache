"""Unit & parity tests for ShadowCache Numba kernels, vector store, calibrator, and policies."""

from __future__ import annotations

import time
import numpy as np
import pytest

from shadowcache.config import ShadowCacheConfig
from shadowcache.controller import (
    LFUPolicy,
    RollingWindow,
    ShadowCacheController,
    ShadowCachePolicy,
    compute_hhi,
)
from shadowcache.embedder import HashEmbedder
from shadowcache.extract import extract_request_context
from shadowcache.kernel import (
    PrefixCacheLRU,
    ReplayEvent,
    eval_cache_set_ring_jit,
    evaluate_candidates_python,
    evaluate_direct_ring_jit,
    evaluate_full_ring_jit,
    evaluate_sampled_ring_jit,
)
from shadowcache.store import SemanticVectorStore
from shadowcache.telemetry import DampedPhysicsCalibrator, parse_vllm_prometheus


def test_numba_ring_buffer_parity_with_python_reference() -> None:
    rng = np.random.default_rng(123)
    buf_len = 64
    win = RollingWindow(buf_len)
    # Push 95 events so ring buffer wraps around cleanly
    for t in range(95):
        doc = int(rng.integers(0, 8))
        q = int(rng.integers(0, 4))
        kid = doc * 10 + q + 1
        win.append(ReplayEvent(document_id=doc, key_id=kid, prefix_cost=6.0 + (doc % 3), base_cost=1.0))

    r_docs, r_keys, r_ps, r_rs, start_idx, size = win.ring_view()
    docs_c, keys_c, ps_c, rs_c = win.snapshot_chronological()
    cache_keys = [1, 2, 11, 12, 21, 31, 41, 51]
    cache_arr = np.asarray(cache_keys, dtype=np.int32)
    cand_key = 3
    prefix_cap = 3

    py_base, py_dc, py_de, py_full = evaluate_candidates_python(
        docs_c.tolist(), keys_c.tolist(), ps_c.tolist(), rs_c.tolist(), cache_keys, cand_key, prefix_cap
    )
    jit_base, jit_dc, jit_de, jit_full = evaluate_full_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, cand_key, prefix_cap
    )
    dir_base, dir_dc, dir_de = evaluate_direct_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, cand_key, prefix_cap
    )

    assert np.isclose(jit_base, py_base, atol=1e-9)
    assert np.isclose(jit_dc, py_dc, atol=1e-9)
    assert np.allclose(jit_de, py_de, atol=1e-9)
    assert np.allclose(jit_full, py_full, atol=1e-9)
    assert np.isclose(dir_base, py_base, atol=1e-9)
    assert np.isclose(dir_dc, py_dc, atol=1e-9)
    assert np.allclose(dir_de, py_de, atol=1e-9)

    # Verify sampled-k kernel matches full replay on every sampled slot
    sorted_keys = np.asarray(sorted(cache_keys), dtype=np.int32)
    sample_slots = np.asarray([0, 2, 5, 7], dtype=np.int32)
    samp_base, samp_costs = evaluate_sampled_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, sorted_keys, sample_slots, cand_key, prefix_cap
    )
    assert np.isclose(samp_base, py_base, atol=1e-9)
    for ci, slot in enumerate(sample_slots):
        evicted_k = int(sorted_keys[slot])
        orig_idx = cache_keys.index(evicted_k)
        assert np.isclose(samp_costs[ci], py_full[orig_idx], atol=1e-9)

    # Verify eval_cache_set_ring_jit matches baseline cost
    set_cost, _, _ = eval_cache_set_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, prefix_cap
    )
    assert np.isclose(set_cost, py_base, atol=1e-9)


def test_store_zero_resurrection_ttl_and_invalidation() -> None:
    emb = HashEmbedder()
    store = SemanticVectorStore(similarity_threshold=0.90, backend="numpy", entry_ttl_sec=0.05)

    d1_t1 = store.get_or_create_doc_int("tenant_a", "doc_1", "v1")
    d1_t2 = store.get_or_create_doc_int("tenant_b", "doc_1", "v1")
    assert d1_t1 != d1_t2  # Tenant isolation

    v1 = emb.encode("What is the thermal margin of reactor loop 1?")
    v2 = emb.encode("What is the coolant flow rate of reactor loop 1?")
    k1 = store.match_or_create_cluster_id(d1_t1, v1)
    k2 = store.match_or_create_cluster_id(d1_t1, v2)

    now = time.monotonic()
    store.put_answer(k1, d1_t1, "tenant_a", "doc_1", "v1", v1, {"ans": "42C"}, now=now)
    store.put_answer(k2, d1_t1, "tenant_a", "doc_1", "v1", v2, {"ans": "120kg/s"}, now=now)
    assert store.active_answer_count() == 2

    # Tenant B must never see Tenant A's answer
    assert store.lookup(d1_t2, v1, {k1, k2}, now=now) is None
    # Tenant A gets exact hit
    hit = store.lookup(d1_t1, v1, {k1, k2}, now=now)
    assert hit is not None and hit.answer.response_payload["ans"] == "42C"

    # Prune k1 physically (zero resurrection)
    removed = store.prune_inactive({k2})
    assert removed == 1
    assert store.active_answer_count() == 1
    assert store.lookup(d1_t1, v1, {k1, k2}, now=now) is None

    # TTL expiration removes k2 lazily
    assert store.lookup(d1_t1, v2, {k2}, now=now + 0.1) is None
    assert store.active_answer_count() == 0

    # Explicit document invalidation
    store.entry_ttl_sec = 0.0
    store.put_answer(k1, d1_t1, "tenant_a", "doc_1", "v1", v1, {"ans": "42C"})
    removed_ids = store.invalidate(namespace="tenant_a", doc_key="doc_1")
    assert removed_ids == [k1]
    assert store.active_answer_count() == 0


def test_damped_physics_calibrator_high_and_low_pr() -> None:
    cal = DampedPhysicsCalibrator(auto_calibrate=True, ema_min_alpha=0.05)
    # Neutral 1:1 prior before both warm and cold observations exist
    assert cal.estimate_pr(4096) == (1.0, 1.0)

    # High P/R regime (long context, cold=1.1s, warm=0.1s at 4096 tokens -> P/R ~ 10)
    for _ in range(15):
        cal.observe(latency_sec=0.10, prompt_tokens=4096, prefix_hit=True)
        cal.observe(latency_sec=1.10, prompt_tokens=4096, prefix_hit=False)
    p_hi, r_hi = cal.estimate_pr(4096)
    assert (p_hi / r_hi) > 8.0

    # Short-context P/R < 1 regime (cold=0.13s, warm=0.10s at 1024 tokens -> P/R ~ 0.3)
    cal.reset()
    for _ in range(15):
        cal.observe(latency_sec=0.10, prompt_tokens=1024, prefix_hit=True)
        cal.observe(latency_sec=0.13, prompt_tokens=1024, prefix_hit=False)
    p_lo, r_lo = cal.estimate_pr(1024)
    assert (p_lo / r_lo) < 0.6


def test_shadowcache_concentrates_and_beats_lfu_at_high_pr() -> None:
    """Verify ShadowCache reduces total compute vs LFU under long-context P/R=8 thrashing."""
    rng = np.random.default_rng(7)
    n_docs, q_per_doc = 8, 4
    sem_cap, pref_cap = 16, 4
    p_cost, r_cost = 8.0, 1.0

    # Build 1200-request predictable_sequences stream
    stream: list[tuple[int, int]] = []
    while len(stream) < 1200:
        d = int(rng.integers(0, n_docs))
        order = rng.permutation(q_per_doc)
        for q in order[:3]:
            stream.append((d, d * 100 + int(q) + 1))

    def _run(policy) -> tuple[float, float]:
        lru = PrefixCacheLRU(pref_cap)
        cost = 0.0
        for t, (d, kid) in enumerate(stream):
            ev = ReplayEvent(document_id=d, key_id=kid, prefix_cost=p_cost, base_cost=r_cost)
            if kid in policy.cache:
                policy.on_hit(ev)
            else:
                p_hit = lru.access(d)
                policy.on_miss(ev)
                if t >= 300:
                    cost += r_cost if p_hit else (p_cost + r_cost)
        return cost, compute_hhi(policy.doc_distribution())

    lfu_cost, lfu_hhi = _run(LFUPolicy(sem_cap, pref_cap, window_size=256, seed=7))
    sc_cost, sc_hhi = _run(
        ShadowCachePolicy(sem_cap, pref_cap, window_size=256, seed=7, margin_p_mult=1.0, sample_k=None)
    )
    assert sc_cost < lfu_cost
    assert sc_hhi > lfu_hhi


def test_prometheus_parser_and_request_extractor() -> None:
    sample = """
# HELP vllm:prefix_cache_hits_total Prefix hits
vllm:prefix_cache_hits_total{model_name="mistral"} 45000.0
vllm:prefix_cache_queries_total{model_name="mistral"} 60000.0
vllm:kv_cache_usage_perc{model_name="mistral"} 0.81
"""
    snap = parse_vllm_prometheus(sample)
    assert snap.prefix_cache_hits_total == 45000.0
    assert snap.prefix_cache_queries_total == 60000.0
    assert snap.cumulative_prefix_hit_rate == pytest.approx(0.75)
    assert snap.kv_cache_usage_perc == pytest.approx(0.81)

    long_doc = "A" * 400
    ext = extract_request_context(
        {
            "model": "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4",
            "messages": [
                {"role": "system", "content": long_doc},
                {"role": "user", "content": "What is the key result?"},
            ],
            "temperature": 0.0,
        }
    )
    assert ext.cacheable
    assert ext.doc_id is not None and ext.doc_id.startswith("doc_")
    assert ext.query_text == "What is the key result?"

    # High temperature must bypass conservatively
    ext_hi = extract_request_context(
        {
            "model": "mistral",
            "messages": [{"role": "system", "content": long_doc}, {"role": "user", "content": "hi"}],
            "temperature": 0.9,
        }
    )
    assert not ext_hi.cacheable and ext_hi.bypass_reason == "high_temperature"


def test_calibrator_concurrency_hol_blocking_and_cot_reasoning() -> None:
    from shadowcache.telemetry import DampedPhysicsCalibrator

    # 1. C=4 head-of-line blocking: 70% of warm hits stalled 3.5-8.0s behind cold prefills,
    #    30% uncontended at ~0.18s for 48-token answers; cold 12k prefills take ~5.8s.
    cal = DampedPhysicsCalibrator(auto_calibrate=True)
    for i in range(40):
        lat = 0.18 if (i % 10) < 3 else (3.5 + (i % 5) * 1.1)
        cal.observe(latency_sec=lat, prompt_tokens=12000, prefix_hit=True, output_tokens=48)
    for i in range(20):
        cal.observe(latency_sec=5.8 + (i % 3) * 0.4, prompt_tokens=12000, prefix_hit=False, output_tokens=48)
    p_est, r_est = cal.estimate_pr(12000)
    assert p_est / r_est > 20.0, f"Expected high P/R despite HOL blocking, got {p_est/r_est:.2f}x"

    # 2. Heterogeneous CoT reasoning (30% short 20-tok answers, 70% long 1,500-tok answers, 2k prompt)
    #    Output-token normalization must prevent p20 from underestimating R and falsely inflating P/R.
    cal_cot = DampedPhysicsCalibrator(auto_calibrate=True)
    for i in range(40):
        out_toks = 20 if (i % 10) < 3 else 1500
        cal_cot.observe(latency_sec=0.005 * out_toks, prompt_tokens=2048, prefix_hit=True, output_tokens=out_toks)
    for i in range(15):
        out_toks = 1500
        cal_cot.observe(latency_sec=0.35 + 0.005 * out_toks, prompt_tokens=2048, prefix_hit=False, output_tokens=out_toks)
    p_cot, r_cot = cal_cot.estimate_pr(2048)
    assert p_cot / r_cot < 0.2, f"Expected P/R < 0.2 on CoT reasoning, got {p_cot/r_cot:.2f}x"
