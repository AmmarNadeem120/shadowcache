"""End-to-end ASGI tests for the OpenAI-compatible ShadowCache HTTP proxy."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import pytest

from shadowcache.config import ShadowCacheConfig
from shadowcache.proxy import create_app


def _make_fake_upstream() -> tuple[FastAPI, dict[str, int]]:
    upstream = FastAPI()
    calls = {"chat": 0, "comp": 0, "stream": 0}

    @upstream.post("/v1/chat/completions")
    async def chat(request: FastAPIRequest):
        body = await request.json()
        if body.get("stream"):
            calls["stream"] += 1

            async def _sse():
                c1 = {
                    "id": "chatcmpl-up",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body.get("model", "m"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Streamed "}, "finish_reason": None}],
                }
                c2 = {
                    "id": "chatcmpl-up",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body.get("model", "m"),
                    "choices": [{"index": 0, "delta": {"content": "answer!"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 2048,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 1800},
                    },
                }
                yield f"data: {json.dumps(c1)}\n\n".encode("utf-8")
                yield f"data: {json.dumps(c2)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        calls["chat"] += 1
        user_msg = body["messages"][-1]["content"]
        return JSONResponse(
            {
                "id": "chatcmpl-up",
                "object": "chat.completion",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Reply #{calls['chat']} to: {user_msg}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 4096,
                    "completion_tokens": 16,
                    "prompt_tokens_details": {"cached_tokens": 0 if calls["chat"] == 1 else 3800},
                },
            }
        )

    @upstream.post("/v1/completions")
    async def comp(request: FastAPIRequest):
        body = await request.json()
        calls["comp"] += 1
        return JSONResponse(
            {
                "id": "cmpl-up",
                "object": "text_completion",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [{"index": 0, "text": f"Completion #{calls['comp']}", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1024, "completion_tokens": 8},
            }
        )

    @upstream.get("/v1/models")
    async def models():
        return JSONResponse({"object": "list", "data": [{"id": "mistral-large-3", "object": "model"}]})

    return upstream, calls


def test_proxy_chat_sse_invalidation_reset_and_concurrency() -> None:
    async def _run() -> None:
        upstream, calls = _make_fake_upstream()
        cfg = ShadowCacheConfig(
            upstream_url="http://upstream.test",
            policy="shadowcache",
            semantic_cap=4,
            prefix_cap=2,
            window_size=64,
            eval_interval=1,
            use_mock_embedder=True,
            vector_backend="numpy",
            metrics_poll_interval_sec=0.0,
            async_replay=True,
        )
        app = create_app(cfg, transport=httpx.ASGITransport(app=upstream))

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                # 1. Health + /v1/models passthrough
                h = await client.get("/health")
                assert h.status_code == 200 and h.json()["status"] == "ok"
                m = await client.get("/v1/models")
                assert m.status_code == 200 and m.json()["data"][0]["id"] == "mistral-large-3"

                doc_a = "Technical Specification A: " + ("coolant pressure limits " * 25)
                doc_b = "Technical Specification B: " + ("propulsion nozzle geometry " * 25)

                # 2. First chat request -> MISS, second identical -> HIT, paraphrase -> HIT
                p1 = {
                    "model": "mistral-large-3",
                    "messages": [
                        {"role": "system", "content": doc_a},
                        {"role": "user", "content": "What is the primary coolant pressure limit?"},
                    ],
                    "temperature": 0.0,
                }
                r1 = await client.post("/v1/chat/completions", json=p1)
                assert r1.status_code == 200
                assert r1.headers["X-ShadowCache-Status"] == "MISS"
                assert calls["chat"] == 1

                r2 = await client.post("/v1/chat/completions", json=p1)
                assert r2.status_code == 200
                assert r2.headers["X-ShadowCache-Status"] == "HIT"
                assert r2.json()["choices"][0]["message"]["content"] == r1.json()["choices"][0]["message"]["content"]
                assert calls["chat"] == 1  # Zero upstream call on HIT

                # Different document with exact same question must NOT collide
                p_other_doc = {
                    "model": "mistral-large-3",
                    "messages": [
                        {"role": "system", "content": doc_b},
                        {"role": "user", "content": "What is the primary coolant pressure limit?"},
                    ],
                    "temperature": 0.0,
                }
                r_other = await client.post("/v1/chat/completions", json=p_other_doc)
                assert r_other.headers["X-ShadowCache-Status"] == "MISS"
                assert calls["chat"] == 2

                # 3. Streaming SSE: miss streams & caches, second streaming request replays cached SSE
                p_stream = {
                    "model": "mistral-large-3",
                    "messages": [
                        {"role": "system", "content": doc_a},
                        {"role": "user", "content": "Summarize the startup procedure for loop beta."},
                    ],
                    "temperature": 0.0,
                    "stream": True,
                }
                rs1 = await client.post("/v1/chat/completions", json=p_stream)
                assert rs1.status_code == 200
                assert rs1.headers["X-ShadowCache-Status"] == "MISS"
                assert "Streamed " in rs1.text and "answer!" in rs1.text and "[DONE]" in rs1.text
                assert calls["stream"] == 1

                rs2 = await client.post("/v1/chat/completions", json=p_stream)
                assert rs2.status_code == 200
                assert rs2.headers["X-ShadowCache-Status"] == "HIT"
                assert "Streamed answer!" in rs2.text and "[DONE]" in rs2.text
                assert calls["stream"] == 1  # Served purely from ShadowCache

                # 4. /v1/completions miss -> hit
                pc = {
                    "model": "mistral-large-3",
                    "prompt": doc_a + "\n\nQuestion: What is the valve rating?",
                    "temperature": 0.0,
                }
                rc1 = await client.post("/v1/completions", json=pc)
                assert rc1.headers["X-ShadowCache-Status"] == "MISS"
                rc2 = await client.post("/v1/completions", json=pc)
                assert rc2.headers["X-ShadowCache-Status"] == "HIT"
                assert calls["comp"] == 1

                # 5. Bypass header
                rb = await client.post(
                    "/v1/chat/completions", json=p1, headers={"X-ShadowCache-Bypass": "true"}
                )
                assert rb.headers["X-ShadowCache-Status"] == "BYPASS"

                # 6. Document invalidation forces subsequent miss
                doc_a_id = r1.headers["X-ShadowCache-Doc-ID"]
                inv = await client.post("/admin/invalidate", json={"doc_id": doc_a_id})
                assert inv.status_code == 200 and inv.json()["invalidated"] >= 1
                r_after_inv = await client.post("/v1/chat/completions", json=p1)
                assert r_after_inv.headers["X-ShadowCache-Status"] == "MISS"

                # 7. Concurrent async load preserves strict capacity bound (semantic_cap=4)
                async def _burst(i: int):
                    body = {
                        "model": "mistral-large-3",
                        "messages": [
                            {"role": "system", "content": f"Doc {i % 6}: " + ("context block " * 30)},
                            {"role": "user", "content": f"Measure metric uniq{i} for channel {i % 3}?"},
                        ],
                        "temperature": 0.0,
                    }
                    resp = await client.post("/v1/chat/completions", json=body)
                    assert resp.status_code == 200

                await asyncio.gather(*(_burst(i) for i in range(24)))
                await asyncio.sleep(0.15)  # Allow any async replay tasks to flush

                stats = (await client.get("/shadowcache/stats")).json()
                assert stats["active_answers"] <= 4
                assert stats["semantic_hits"] >= 3

                corp_resp = await client.get("/shadowcache/corpus")
                assert corp_resp.status_code == 200 and len(corp_resp.json()["documents"]) == 12
                ui_resp = await client.get("/ui")
                assert ui_resp.status_code == 200 and "ShadowCache Enterprise RAG Console" in ui_resp.text
                slots_resp = await client.get("/shadowcache/slots")
                assert slots_resp.status_code == 200
                slots_json = slots_resp.json()
                assert len(slots_json["slots"]) <= 4
                assert len(slots_json["recent_events"]) >= 1

                metrics_txt = (await client.get("/metrics")).text
                assert "shadowcache_semantic_hits_total" in metrics_txt
                assert "shadowcache_doc_concentration_hhi" in metrics_txt

                # 8. Live policy reset via /admin/reset
                rst = await client.post("/admin/reset", json={"policy": "lfu", "semantic_cap": 8})
                assert rst.status_code == 200 and rst.json()["policy"] == "lfu"
                stats2 = (await client.get("/shadowcache/stats")).json()
                assert stats2["policy"] == "lfu" and stats2["active_answers"] == 0

    asyncio.run(_run())


def test_mock_vllm_sse_streaming_through_proxy() -> None:
    from benchmarks.bench_proxy import create_mock_vllm_app

    async def _run() -> None:
        mock_vllm = create_mock_vllm_app(prefix_cap=2, cold_prefill_sec=0.005, warm_decode_sec=0.002)
        cfg = ShadowCacheConfig(
            upstream_url="http://mock-vllm.test",
            policy="shadowcache",
            semantic_cap=4,
            prefix_cap=2,
            window_size=32,
            eval_interval=1,
            use_mock_embedder=True,
            vector_backend="numpy",
            metrics_poll_interval_sec=0.0,
            async_replay=False,
        )
        app = create_app(cfg, transport=httpx.ASGITransport(app=mock_vllm))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                doc = "Long system manual: " + ("pressure limit specification " * 30)
                payload = {
                    "model": "mistral-demo",
                    "messages": [
                        {"role": "system", "content": doc},
                        {"role": "user", "content": "What is the pressure limit?"},
                    ],
                    "temperature": 0.0,
                    "stream": True,
                }
                r1 = await client.post("/v1/chat/completions", json=payload)
                assert r1.status_code == 200
                assert r1.headers["X-ShadowCache-Status"] == "MISS"
                assert "\"Verified\"" in r1.text and "\" metric\"" in r1.text and "[DONE]" in r1.text

                r2 = await client.post("/v1/chat/completions", json=payload)
                assert r2.status_code == 200
                assert r2.headers["X-ShadowCache-Status"] == "HIT"
                assert "Verified metric answer" in r2.text and "[DONE]" in r2.text

                stats = (await client.get("/shadowcache/stats")).json()
                assert stats["total_uncached_prefill_tokens"] > 0

    asyncio.run(_run())
