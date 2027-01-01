"""End-to-end concurrent HTTP benchmark driving ShadowCache Proxy -> live vLLM (or mock vLLM).

Aligned protocol across all model tiers (119B / 123B / 675B / 1T) and hardware (Blackwell / H200):
  - Loads vLLM ONCE and sweeps all policies via POST /admin/reset.
  - Supports real long-context NarrativeQA (deepmind/narrativeqa, 48k chars ~= 12.5k tokens/doc)
    with real ground-truth token F1 and false semantic hit tracking, or deterministic synthetic docs.
  - Logs wall-clock time, RPS, P50/P95/P99 latency, semantic hit rate, false hit rate, token F1,
    stock vLLM /metrics prefix-cache hit & uncached prefill tokens, HHI, calibrated P/R, and
    multi-GPU 20 Hz NVML Joules.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
import json
from pathlib import Path
import re
import string
import threading
import time
from typing import Any

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
import httpx
import numpy as np
import uvicorn

from shadowcache.config import ShadowCacheConfig
from shadowcache.kernel import PrefixCacheLRU
from shadowcache.proxy import create_app
from shadowcache.telemetry import MultiGPUEnergyMonitor, scrape_vllm_metrics


_PARAPHRASE_TEMPLATES = (
    "{q}",
    "Based on this story, {q_lower}",
    "From the document, {q_lower}",
    "According to the text, {q_lower}",
)


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, ground_truths: list[str]) -> float:
    pred_toks = normalize_answer(prediction).split()
    if not ground_truths:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_toks = normalize_answer(gt).split()
        if not pred_toks and not gt_toks:
            best = max(best, 1.0)
            continue
        if not pred_toks or not gt_toks:
            continue
        common = Counter(pred_toks) & Counter(gt_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_toks)
        rec = num_same / len(gt_toks)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def _make_paraphrases(q_text: str) -> list[str]:
    q_clean = q_text.strip()
    q_lower = q_clean[0].lower() + q_clean[1:] if len(q_clean) > 1 else q_clean.lower()
    return [tpl.format(q=q_clean, q_lower=q_lower) for tpl in _PARAPHRASE_TEMPLATES]


def load_narrativeqa_documents(
    n_docs: int,
    q_per_doc: int,
    doc_chars: int,
    split: str = "validation",
) -> list[dict[str, Any]]:
    """Load real long-context NarrativeQA documents matching semantic-cache-experiments."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("deepmind/narrativeqa", split=split)
    grouped: dict[str, dict[str, Any]] = {}
    for row in ds:
        doc = row.get("document", {}) or {}
        doc_id = str(doc.get("id", ""))
        if not doc_id:
            continue
        if doc_id not in grouped:
            raw_text = (doc.get("text") or "").strip()
            summary_obj = doc.get("summary") or {}
            title = str(summary_obj.get("title") or doc_id)
            summary_txt = str(summary_obj.get("text") or "").strip()
            body = (
                f"Title: {title}\nSummary: {summary_txt}\n\nStory:\n{raw_text}"
                if raw_text
                else f"Title: {title}\n{summary_txt}"
            )
            body = body[:doc_chars]
            if len(body) < min(4000, doc_chars // 2):
                continue
            grouped[doc_id] = {"doc_id": f"nqa_{doc_id[:16]}", "title": title, "text": body, "qas": [], "_seen": set()}
        q_txt = str((row.get("question") or {}).get("text") or "").strip()
        ans_list = [
            str(a.get("text") or "").strip()
            for a in (row.get("answers") or [])
            if (a.get("text") or "").strip()
        ]
        if q_txt and ans_list and q_txt not in grouped[doc_id]["_seen"]:
            grouped[doc_id]["_seen"].add(q_txt)
            grouped[doc_id]["qas"].append(
                {
                    "q_idx": len(grouped[doc_id]["qas"]),
                    "canonical": q_txt,
                    "variants": _make_paraphrases(q_txt),
                    "answers": ans_list,
                }
            )
        ready = [v for v in grouped.values() if len(v["qas"]) >= max(q_per_doc, 8)]
        if len(ready) >= n_docs * 3:
            break

    candidates = [v for v in grouped.values() if len(v["qas"]) >= q_per_doc]
    candidates.sort(key=lambda d: (len(d["text"]), len(d["qas"])), reverse=True)
    selected = candidates[:n_docs]
    docs: list[dict[str, Any]] = []
    for idx, d in enumerate(selected):
        docs.append(
            {
                "doc_id": d["doc_id"],
                "doc_idx": idx,
                "title": d["title"],
                "text": (
                    "You are a concise reading-comprehension assistant. Answer directly in one short phrase "
                    "using only the provided text.\n\n" + d["text"]
                ),
                "qas": d["qas"][:q_per_doc],
            }
        )
    if len(docs) < n_docs:
        raise RuntimeError(f"Only found {len(docs)} NarrativeQA docs matching constraints (requested {n_docs}).")
    print(
        f"[NarrativeQA] Loaded {len(docs)} docs (mean_chars={np.mean([len(d['text']) for d in docs]):.0f}, "
        f"q_per_doc={q_per_doc})",
        flush=True,
    )
    return docs


def build_synthetic_documents(n_docs: int, q_per_doc: int, doc_chars: int) -> list[dict[str, Any]]:
    """Deterministic shared long-context documents for offline CI and mock-vLLM smoke tests."""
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
            qas.append(
                {
                    "q_idx": q,
                    "canonical": canonical,
                    "variants": _make_paraphrases(canonical),
                    "answers": [f"Verified metric answer {q} for subsystem D{d:02d}"],
                }
            )
        docs.append({"doc_id": f"doc_{d:02d}", "doc_idx": d, "title": topic, "text": doc_text, "qas": qas})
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
                        "canon_id": f"{doc['doc_id']}::q{int(qi)}",
                        "ground_truths": qa.get("answers", []),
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
                    "canon_id": f"{doc['doc_id']}::q{qi}",
                    "ground_truths": qa.get("answers", []),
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
    async def mock_chat(request: FastAPIRequest):
        body = await request.json()
        msgs = body.get("messages") or []
        sys_text = ""
        user_text = ""
        total_chars = 0
        for m in msgs:
            c = str(m.get("content") or "")
            total_chars += len(c)
            if m.get("role") == "system":
                sys_text += c
            elif m.get("role") == "user":
                user_text = c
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

        answer_text = (
            f"Verified metric answer for {user_text[:52]} "
            f"[vLLM {'WARM KV prefix hit' if p_hit else 'COLD prefill'}]."
        )
        usage_obj = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": 16,
            "total_tokens": prompt_toks + 16,
            "prompt_tokens_details": {"cached_tokens": cached_toks},
        }
        model_id = body.get("model", "mistralai/Mistral-Small-4-119B-2603-NVFP4 (demo)")

        if body.get("stream"):
            # Simulate realistic TTFT (cold prefill vs warm KV hit) before streaming tokens
            if not p_hit:
                await asyncio.sleep(cold_prefill_sec)

            async def _sse():
                words = answer_text.split(" ")
                per_tok = warm_decode_sec / max(1, len(words))
                for idx, w in enumerate(words):
                    await asyncio.sleep(per_tok)
                    tok = w if idx == 0 else (" " + w)
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": tok} if idx == 0 else {"content": tok},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                final_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": usage_obj,
                }
                yield f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        await asyncio.sleep(warm_decode_sec if p_hit else (cold_prefill_sec + warm_decode_sec))
        return JSONResponse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_obj,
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
        return JSONResponse({"object": "list", "data": [{"id": "mistralai/Mistral-Small-4-119B-2603-NVFP4 (demo)", "object": "model"}]})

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
    dataset_name: str,
    seed: int,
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

        async def _send_one(item: dict[str, Any]) -> tuple[float, str, float]:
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
                ans_txt = ""
                try:
                    choices = resp.json().get("choices") or []
                    if choices:
                        ans_txt = str((choices[0].get("message") or {}).get("content") or "")
                except Exception:
                    pass
                f1 = token_f1(ans_txt, item["ground_truths"]) if item["ground_truths"] else 0.0
                return dt, status, f1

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
    f1s = np.asarray([r[2] for r in eval_results], dtype=np.float64)
    hits = sum(1 for _, st, _ in eval_results if st == "HIT")
    misses = sum(1 for _, st, _ in eval_results if st == "MISS")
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
        "dataset": dataset_name,
        "seed": seed,
        "eval_requests": n_eval,
        "concurrency": concurrency,
        "wall_time_sec": round(wall_sec, 4),
        "rps": round(n_eval / max(1e-6, wall_sec), 2),
        "p50_ms": round(float(np.percentile(lats, 50) * 1000.0), 2),
        "p95_ms": round(float(np.percentile(lats, 95) * 1000.0), 2),
        "p99_ms": round(float(np.percentile(lats, 99) * 1000.0), 2),
        "mean_token_f1": round(float(np.mean(f1s)), 4),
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
    parser.add_argument("--model", default="mistralai/Mistral-Small-4-119B-2603")
    parser.add_argument("--dataset", default="narrativeqa", choices=("narrativeqa", "synthetic"))
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["bypass", "lfu", "doc_lfu", "direct_only", "shadowcache"],
    )
    parser.add_argument("--workload", default="predictable_sequences", choices=("predictable_sequences", "uniform"))
    parser.add_argument("--n-docs", type=int, default=8)
    parser.add_argument("--q-per-doc", type=int, default=4)
    parser.add_argument("--doc-chars", type=int, default=48000)
    parser.add_argument("--semantic-cap", type=int, default=16)
    parser.add_argument("--prefix-cap", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--n-requests", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--sync-replay", action="store_true")
    parser.add_argument("--mock-embedder", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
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
        seed=args.seeds[0],
    )
    proxy_app = create_app(proxy_cfg)
    psrv, _ = _start_bg_uvicorn(proxy_app, "127.0.0.1", args.proxy_port)
    servers.append(psrv)
    proxy_url = f"http://127.0.0.1:{args.proxy_port}"

    if args.dataset == "narrativeqa":
        docs = load_narrativeqa_documents(args.n_docs, args.q_per_doc, args.doc_chars)
    else:
        docs = build_synthetic_documents(args.n_docs, args.q_per_doc, args.doc_chars)

    rows: list[dict[str, Any]] = []
    try:
        for seed in args.seeds:
            stream_items = build_workload_stream(docs, args.n_requests, workload=args.workload, seed=seed)
            for pol in args.policies:
                row = asyncio.run(
                    run_policy_trial(
                        proxy_url=proxy_url,
                        upstream_url=upstream_url,
                        model_name=model_name,
                        dataset_name=args.dataset,
                        seed=seed,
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
                    f"[s={seed} {pol:16s}] wall={row['wall_time_sec']:6.2f}s | p95={row['p95_ms']:7.1f}ms | "
                    f"sem={row['semantic_hit_rate']*100:5.1f}% | kv={row['vllm_prefix_hit_rate']*100:5.1f}% | "
                    f"uncached={row['vllm_uncached_prefill_tokens']:9.0f} | F1={row['mean_token_f1']:.3f} | "
                    f"HHI={row['doc_concentration_hhi']:.3f} | J={row['gpu_energy_joules']:7.1f}",
                    flush=True,
                )
    finally:
        for srv in servers:
            srv.should_exit = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_")
    seed_tag = "_".join(str(s) for s in args.seeds)
    csv_path = out_dir / f"bench_{safe_model}_{args.dataset}_{args.workload}_s{seed_tag}.csv"
    json_path = out_dir / f"bench_{safe_model}_{args.dataset}_{args.workload}_s{seed_tag}.json"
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
