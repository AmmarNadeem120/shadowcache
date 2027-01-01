"""End-to-end concurrent HTTP benchmark driving ShadowCache Proxy -> live vLLM (or mock vLLM).

Key design for 100B-675B models:
  Loads the huge vLLM model ONCE, starts ShadowCache in front of it, and sweeps all policies
  (bypass, lfu, lru, static_concentration, doc_lfu, direct_only, shadowcache) via POST /admin/reset
  while recording multi-GPU NVML Joules, P50/P95/P99 latency, throughput, and live vLLM /metrics
  prefix-cache hit tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import JSONResponse, PlainTextResponse
import httpx
import numpy as np
import uvicorn

from shadowcache.config import ShadowCacheConfig
from shadowcache.kernel import PrefixCacheLRU
from shadowcache.proxy import create_app
from shadowcache.telemetry import MultiGPUEnergyMonitor, scrape_vllm_metrics


def build_synthetic_documents(n_docs: int, q_per_doc: int, doc_chars: int) -> list[dict[str, Any]]:
    """Build deterministic shared long-context documents and paraphrased QA queries."""
    topics = [
        "reactor thermodynamics and coolant loop transients",
        "distributed KV prefix caching and paged memory blocks",
        "sparse mixture-of-experts routing and tensor parallelism",
        "aerospace propulsion telemetry and valve timing",
        "fixed-point stabilization in looped transformer layers",
        "compiler register allocation and vector instruction scheduling",
        "financial order-book matching and tail-latency bounds",
        "cryptographic consensus and quorum fault recovery",
        "grid frequency regulation and battery dispatch curves",
        "autonomous navigation sensor fusion and Kalman filtering",
        "satellite orbital mechanics and attitude control thrusters",
        "molecular dynamics force-field approximation kernels",
    ]
    docs: list[dict[str, Any]] = []
    for d in range(n_docs):
        topic = topics[d % len(topics)]
        base_para = (
            f"[Document {d} | Technical Dossier on {topic}] "
            f"Section overview: detailed operational parameters, thermal margins, memory hierarchy "
            f"constraints, failure modes, and benchmark telemetry for subsystem D{d:02d}. "
        )
        reps = max(1, (doc_chars // len(base_para)) + 1)
        doc_text = (base_para * reps)[:doc_chars]
        qas: list[dict[str, Any]] = []
        for q in range(q_per_doc):
            canonical = f"What is the primary specification metric {q} for subsystem D{d:02d} in {topic}?"
            paraphrases = [
                canonical,
                f"According to this document, what is the primary specification metric {q} for subsystem D{d:02d} in {topic}?",
                f"From the paper, state the primary specification metric {q} for subsystem D{d:02d} in {topic}.",
            ]
            qas.append({"q_idx": q, "variants": paraphrases})
        docs.append({"doc_id": f"doc_{d:02d}", "doc_idx": d, "text": doc_text, "qas": qas})
    return docs


def build_workload_stream(
    docs: list[dict[str, Any]],
    n_requests: int,
    workload: str = "predictable_sequences",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate predictable_sequences or uniform shared-document workload stream."""
    rng = np.random.default_rng(seed)
    n_docs = len(docs)
    stream: list[dict[str, Any]] = []
    if workload == "predictable_sequences":
        seq_len = 3
        while len(stream) < n_requests:
            d = int(rng.integers(0, n_docs))
            doc = docs[d]
            q_order = rng.permutation(len(doc["qas"]))
            for qi in q_order[:seq_len]:
                if len(stream) >= n_requests:
                    break
                qa = doc["qas"][int(qi)]
                variant = qa["variants"][int(rng.integers(0, len(qa["variants"])))]
                stream.append(
                    {
                        "doc_id": doc["doc_id"],
                        "doc_idx": d,
                        "doc_text": doc["text"],
                        "query_text": variant,
                        "q_idx": int(qi),
                    }
                )
    else:
        for _ in range(n_requests):
            d = int(rng.integers(0, n_docs))
            doc = docs[d]
            qi = int(rng.integers(0, len(doc["qas"])))
            qa = doc["qas"][qi]
            variant = qa["variants"][int(rng.integers(0, len(qa["variants"])))]
            stream.append(
                {
                    "doc_id": doc["doc_id"],
                    "doc_idx": d,
                    "doc_text": doc["text"],
                    "query_text": variant,
                    "q_idx": qi,
                }
            )
    return stream


def create_mock_vllm_app(prefix_cap: int = 4, cold_prefill_sec: float = 0.045, warm_decode_sec: float = 0.005) -> FastAPI:
    """Realistic local mock vLLM server with LRU prefix cache, cold/warm latency, and Prometheus /metrics."""
    mock_app = FastAPI(title="Mock vLLM")
    lru = PrefixCacheLRU(prefix_cap)
    lock = threading.Lock()
    state = {"hits_tokens": 0.0, "query_tokens": 0.0, "doc_map": {}, "next_id": 1}

    @mock_app.post("/v1/chat/completions")
    async def mock_chat(request: FastAPIRequest) -> JSONResponse:
        body = await request.json()
        msgs = body.get("messages") or []
        sys_text = ""
        total_chars = 0
        for m in msgs:
            c = str(m.get("content") or "")
            total_chars += len(c)
            if m.get("role") == "system":
                sys_text += c
        prompt_toks = max(64, total_chars // 4)
        with lock:
            d_key = sys_text[:256]
            if d_key not in state["doc_map"]:
                state["doc_map"][d_key] = state["next_id"]
                state["next_id"] += 1
            doc_int = state["doc_map"][d_key]
            p_hit = lru.access(doc_int)
            cached_toks = int(prompt_toks * 0.92) if p_hit else 0
            state["query_tokens"] += float(prompt_toks)
            state["hits_tokens"] += float(cached_toks)

        await asyncio.sleep(warm_decode_sec if p_hit else (cold_prefill_sec + warm_decode_sec))
        return JSONResponse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mock-mistral"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Verified metric answer for {d_key[:24]}."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": 12,
                    "total_tokens": prompt_toks + 12,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
        )

    @mock_app.get("/metrics")
    async def mock_metrics() -> PlainTextResponse:
        with lock:
            h = state["hits_tokens"]
            q = state["query_tokens"]
        text = (
            f"vllm:prefix_cache_hits_total {h}\n"
            f"vllm:prefix_cache_queries_total {q}\n"
            f"vllm:kv_cache_usage_perc 0.72\n"
        )
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    @mock_app.get("/v1/models")
    async def mock_models() -> JSONResponse:
        return JSONResponse({"object": "list", "data": [{"id": "mock-mistral", "object": "model"}]})

    return mock_app


def _start_bg_uvicorn(app: FastAPI, host: str, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    cfg = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.perf_counter() + 15.0
    while not server.started and time.perf_counter() < deadline:
        time.sleep(0.05)
    return server, thread


async def run_policy_trial(
    proxy_url: str,
    upstream_url: str,
    model_name: str,
    policy: str,
    stream_items: list[dict[str, Any]],
    warmup: int,
    concurrency: int,
    max_tokens: int,
    semantic_cap: int,
    prefix_cap: int,
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        r = await client.post(
            f"{proxy_url}/admin/reset",
            json={"policy": policy, "semantic_cap": semantic_cap, "prefix_cap": prefix_cap},
        )
        r.raise_for_status()

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _send_one(item: dict[str, Any]) -> tuple[float, str]:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": item["doc_text"]},
                    {"role": "user", "content": item["query_text"]},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            headers = {
                "X-ShadowCache-Doc-ID": item["doc_id"],
                "X-ShadowCache-Query": item["query_text"],
            }
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(f"{proxy_url}/v1/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                dt = time.perf_counter() - t0
                status = resp.headers.get("X-ShadowCache-Status", "UNKNOWN")
                return dt, status

        if warmup > 0:
            await asyncio.gather(*(_send_one(it) for it in stream_items[:warmup]))

        m0 = scrape_vllm_metrics(upstream_url)
        s0 = (await client.get(f"{proxy_url}/shadowcache/stats")).json()
        energy_mon = MultiGPUEnergyMonitor(poll_interval_sec=0.05)
        energy_mon.start()
        t_eval0 = time.perf_counter()

        eval_results = await asyncio.gather(*(_send_one(it) for it in stream_items[warmup:]))

        wall_sec = time.perf_counter() - t_eval0
        nvml = energy_mon.stop()
        m1 = scrape_vllm_metrics(upstream_url)
        s1 = (await client.get(f"{proxy_url}/shadowcache/stats")).json()

    lats = np.asarray([r[0] for r in eval_results], dtype=np.float64)
    hits = sum(1 for _, st in eval_results if st == "HIT")
    misses = sum(1 for _, st in eval_results if st == "MISS")
    n_eval = max(1, len(eval_results))

    vllm_hit_toks = 0.0
    vllm_query_toks = 0.0
    if m0 and m1 and m0.prefix_cache_queries_total is not None and m1.prefix_cache_queries_total is not None:
        vllm_query_toks = max(0.0, m1.prefix_cache_queries_total - m0.prefix_cache_queries_total)
        vllm_hit_toks = max(0.0, (m1.prefix_cache_hits_total or 0.0) - (m0.prefix_cache_hits_total or 0.0))
    uncached_prefill_toks = max(0.0, vllm_query_toks - vllm_hit_toks)

    return {
        "policy": policy,
        "model": model_name,
        "eval_requests": n_eval,
        "concurrency": concurrency,
        "wall_time_sec": round(wall_sec, 4),
        "rps": round(n_eval / max(1e-6, wall_sec), 2),
        "p50_ms": round(float(np.percentile(lats, 50) * 1000.0), 2),
        "p95_ms": round(float(np.percentile(lats, 95) * 1000.0), 2),
        "p99_ms": round(float(np.percentile(lats, 99) * 1000.0), 2),
        "semantic_hit_rate": round(hits / n_eval, 4),
        "semantic_hits": hits,
        "llm_calls": misses,
        "vllm_prefix_hit_tokens": round(vllm_hit_toks, 1),
        "vllm_prefix_query_tokens": round(vllm_query_toks, 1),
        "vllm_uncached_prefill_tokens": round(uncached_prefill_toks, 1),
        "vllm_prefix_hit_rate": round((vllm_hit_toks / vllm_query_toks) if vllm_query_toks > 0 else 0.0, 4),
        "doc_concentration_hhi": s1["doc_concentration_hhi"],
        "swaps_made": s1["swaps_made"] - s0["swaps_made"],
        "optimizer_us_per_decision": s1["optimizer_us_per_decision"],
        "calibrated_pr_at_4k": s1["calibrator"]["estimated_pr_at_4k"],
        "gpu_count": int(nvml["gpu_count"]),
        "gpu_energy_joules": round(nvml["gpu_energy_joules"], 2),
        "gpu_peak_power_watts": round(nvml["gpu_peak_power_watts"], 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ShadowCache Proxy against live vLLM or mock upstream.")
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--proxy-port", type=int, default=8091)
    parser.add_argument("--mock-upstream", action="store_true", help="Launch an in-process mock vLLM server")
    parser.add_argument("--mock-upstream-port", type=int, default=8092)
    parser.add_argument("--model", default="mistralai/Mistral-Small-4-119B-2603-NVFP4")
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["bypass", "lfu", "doc_lfu", "direct_only", "shadowcache"],
    )
    parser.add_argument("--workload", default="predictable_sequences", choices=("predictable_sequences", "uniform"))
    parser.add_argument("--n-docs", type=int, default=8)
    parser.add_argument("--q-per-doc", type=int, default=4)
    parser.add_argument("--doc-chars", type=int, default=24000)
    parser.add_argument("--semantic-cap", type=int, default=16)
    parser.add_argument("--prefix-cap", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--n-requests", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--sync-replay", action="store_true")
    parser.add_argument("--mock-embedder", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args(argv)

    servers: list[uvicorn.Server] = []
    upstream_url = args.upstream
    model_name = args.model

    if args.mock_upstream:
        mock_app = create_mock_vllm_app(prefix_cap=args.prefix_cap)
        msrv, _ = _start_bg_uvicorn(mock_app, "127.0.0.1", args.mock_upstream_port)
        servers.append(msrv)
        upstream_url = f"http://127.0.0.1:{args.mock_upstream_port}"
        model_name = "mock-mistral"

    proxy_cfg = ShadowCacheConfig(
        upstream_url=upstream_url,
        policy=args.policies[0],
        semantic_cap=args.semantic_cap,
        prefix_cap=args.prefix_cap,
        window_size=args.window_size,
        eval_interval=args.eval_interval,
        async_replay=not args.sync_replay,
        use_mock_embedder=args.mock_embedder,
        metrics_poll_interval_sec=0.0,
        seed=args.seed,
    )
    proxy_app = create_app(proxy_cfg)
    psrv, _ = _start_bg_uvicorn(proxy_app, "127.0.0.1", args.proxy_port)
    servers.append(psrv)
    proxy_url = f"http://127.0.0.1:{args.proxy_port}"

    docs = build_synthetic_documents(args.n_docs, args.q_per_doc, args.doc_chars)
    stream_items = build_workload_stream(docs, args.n_requests, workload=args.workload, seed=args.seed)

    rows: list[dict[str, Any]] = []
    try:
        for pol in args.policies:
            row = asyncio.run(
                run_policy_trial(
                    proxy_url=proxy_url,
                    upstream_url=upstream_url,
                    model_name=model_name,
                    policy=pol,
                    stream_items=stream_items,
                    warmup=args.warmup,
                    concurrency=args.concurrency,
                    max_tokens=args.max_tokens,
                    semantic_cap=args.semantic_cap,
                    prefix_cap=args.prefix_cap,
                )
            )
            rows.append(row)
            print(
                f"[{pol:20s}] wall={row['wall_time_sec']:6.2f}s | p95={row['p95_ms']:7.1f}ms | "
                f"sem_hit={row['semantic_hit_rate']*100:5.1f}% | kv_hit={row['vllm_prefix_hit_rate']*100:5.1f}% | "
                f"uncached_toks={row['vllm_uncached_prefill_tokens']:9.0f} | HHI={row['doc_concentration_hhi']:.3f} | "
                f"J={row['gpu_energy_joules']:7.1f}",
                flush=True,
            )
    finally:
        for srv in servers:
            srv.should_exit = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_")
    csv_path = out_dir / f"bench_{safe_model}_{args.workload}_s{args.seed}.csv"
    json_path = out_dir / f"bench_{safe_model}_{args.workload}_s{args.seed}.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved results to {csv_path} and {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
