"""Production OpenAI-compatible FastAPI reverse proxy backed by ShadowCacheController."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import time
from typing import Any, AsyncIterator
import uuid

from fastapi import FastAPI, Request as FastAPIRequest, Response
from pathlib import Path
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
import httpx

from .config import ShadowCacheConfig
from .controller import ShadowCacheController
from .corpus import CorpusDocument, load_enterprise_corpus
from .embedder import Embedder
from .extract import extract_request_context


def _extract_usage_tokens(body: dict[str, Any], fallback_prompt_tokens: int) -> tuple[int, int | None, int]:
    """Parse (prompt_tokens, cached_prompt_tokens, completion_tokens) from an OpenAI/vLLM JSON response."""
    usage = body.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or fallback_prompt_tokens or 1)
    comp_toks = int(usage.get("completion_tokens") or 0)
    cached_toks: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        try:
            cached_toks = int(details["cached_tokens"])
        except (TypeError, ValueError):
            cached_toks = None
    return prompt_toks, cached_toks, comp_toks


def _response_text_from_chat(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _response_text_from_completion(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("text") or "")


async def _cached_chat_sse(cached_payload: dict[str, Any], requested_model: str) -> AsyncIterator[bytes]:
    """Replay a cached chat completion as a valid OpenAI SSE stream."""
    cid = f"chatcmpl-sc-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model = str(cached_payload.get("model") or requested_model or "unknown")
    content = _response_text_from_chat(cached_payload)
    finish_reason = "stop"
    choices = cached_payload.get("choices") or []
    if choices and choices[0].get("finish_reason"):
        finish_reason = str(choices[0]["finish_reason"])

    first_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first_chunk)}\n\n".encode("utf-8")

    final_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


async def _cached_completion_sse(cached_payload: dict[str, Any], requested_model: str) -> AsyncIterator[bytes]:
    """Replay a cached text completion as a valid OpenAI SSE stream."""
    cid = f"cmpl-sc-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model = str(cached_payload.get("model") or requested_model or "unknown")
    text = _response_text_from_completion(cached_payload)
    chunk = {
        "id": cid,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


def _synthesize_chat_payload(
    requested_model: str,
    chunks_text: list[str],
    finish_reason: str,
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-sc-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(chunks_text)},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": usage or {},
    }


def _synthesize_completion_payload(
    requested_model: str,
    chunks_text: list[str],
    finish_reason: str,
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": f"cmpl-sc-{uuid.uuid4().hex[:16]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "text": "".join(chunks_text),
                "logprobs": None,
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": usage or {},
    }


def create_app(
    config: ShadowCacheConfig,
    embedder: Embedder | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the OpenAI-compatible ShadowCache FastAPI reverse-proxy application."""
    controller = ShadowCacheController(config, embedder=embedder)
    corpus_docs: list[CorpusDocument] = load_enterprise_corpus(
        corpus_source=config.corpus_source,
        corpus_dir=config.corpus_dir,
        max_docs=config.corpus_max_docs,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        headers: dict[str, str] = {}
        if config.upstream_api_key:
            headers["Authorization"] = f"Bearer {config.upstream_api_key}"
        client = httpx.AsyncClient(
            base_url=config.upstream_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(config.upstream_timeout_sec, connect=15.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
            transport=transport,
        )
        app.state.client = client
        app.state.controller = controller
        stop_ev = asyncio.Event()

        async def _poll_metrics() -> None:
            while not stop_ev.is_set():
                try:
                    if transport is None:
                        await asyncio.to_thread(controller.refresh_vllm_metrics)
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_ev.wait(), timeout=max(0.5, config.metrics_poll_interval_sec))
                except asyncio.TimeoutError:
                    pass

        poll_task = asyncio.create_task(_poll_metrics()) if config.metrics_poll_interval_sec > 0 else None
        try:
            yield
        finally:
            stop_ev.set()
            if poll_task is not None:
                poll_task.cancel()
                try:
                    await poll_task
                except asyncio.CancelledError:
                    pass
            await client.aclose()
            controller.close()

    app = FastAPI(title="ShadowCache Proxy", version="0.1.0", lifespan=lifespan)
    app.state.controller = controller

    def _forward_auth_headers(request: FastAPIRequest) -> dict[str, str]:
        out = {"Content-Type": "application/json"}
        auth = request.headers.get("authorization")
        if auth:
            out["Authorization"] = auth
        return out

    async def _handle_openai_endpoint(request: FastAPIRequest, endpoint_path: str, is_chat: bool) -> Response:
        client: httpx.AsyncClient = request.app.state.client
        payload = await request.json()
        is_stream = bool(payload.get("stream", False))
        requested_model = str(payload.get("model") or "")
        fwd_headers = _forward_auth_headers(request)

        extracted = extract_request_context(
            payload,
            headers=dict(request.headers),
            min_prefix_chars=config.min_prefix_chars,
            max_cacheable_temperature=config.max_cacheable_temperature,
        )

        # Uncacheable or explicit bypass -> transparent upstream pass-through
        if not extracted.cacheable or extracted.doc_id is None or extracted.query_text is None:
            controller.record_bypass()
            if is_stream:
                return await _stream_passthrough(
                    client, endpoint_path, payload, fwd_headers, extracted.bypass_reason or "bypass"
                )
            resp = await client.post(endpoint_path, json=payload, headers=fwd_headers)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers={
                    "X-ShadowCache-Status": "BYPASS",
                    "X-ShadowCache-Reason": extracted.bypass_reason or "bypass",
                    "X-ShadowCache-Policy": controller.policy.name,
                },
            )

        # 1. Semantic cache lookup
        outcome = controller.lookup(
            namespace=extracted.namespace,
            doc_key=extracted.doc_id,
            doc_version=extracted.doc_version,
            query_text=extracted.query_text,
            prompt_tokens_est=extracted.prompt_tokens_est,
        )
        if outcome.hit and outcome.lookup_hit is not None:
            cached = dict(outcome.lookup_hit.answer.response_payload)
            hit_headers = {
                "X-ShadowCache-Status": "HIT",
                "X-ShadowCache-Policy": controller.policy.name,
                "X-ShadowCache-Similarity": f"{outcome.lookup_hit.similarity:.4f}",
                "X-ShadowCache-Doc-ID": extracted.doc_id,
            }
            if is_stream:
                gen = (
                    _cached_chat_sse(cached, requested_model)
                    if is_chat
                    else _cached_completion_sse(cached, requested_model)
                )
                return StreamingResponse(gen, media_type="text/event-stream", headers=hit_headers)
            return JSONResponse(content=cached, headers=hit_headers)

        # 2. Upstream miss forwarding (streaming or non-streaming)
        t0 = time.perf_counter()
        if is_stream:
            upstream_payload = dict(payload)
            stream_opts = dict(upstream_payload.get("stream_options") or {})
            stream_opts.setdefault("include_usage", True)
            upstream_payload["stream_options"] = stream_opts

            req_obj = client.build_request("POST", endpoint_path, json=upstream_payload, headers=fwd_headers)
            up_resp = await client.send(req_obj, stream=True)
            if up_resp.status_code >= 400:
                err_body = await up_resp.aread()
                await up_resp.aclose()
                return Response(
                    content=err_body,
                    status_code=up_resp.status_code,
                    media_type=up_resp.headers.get("content-type", "application/json"),
                    headers={"X-ShadowCache-Status": "MISS-ERROR"},
                )

            async def _tee_stream() -> AsyncIterator[bytes]:
                collected_text: list[str] = []
                final_finish = "stop"
                final_usage: dict[str, Any] | None = None
                try:
                    async for raw_line in up_resp.aiter_lines():
                        yield (raw_line + "\n").encode("utf-8")
                        if not raw_line.startswith("data:"):
                            continue
                        data_str = raw_line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            final_usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                final_finish = str(c0["finish_reason"])
                            if is_chat:
                                delta = c0.get("delta") or {}
                                if delta.get("content"):
                                    collected_text.append(str(delta["content"]))
                            else:
                                if c0.get("text"):
                                    collected_text.append(str(c0["text"]))
                finally:
                    await up_resp.aclose()
                    lat = time.perf_counter() - t0
                    synth = (
                        _synthesize_chat_payload(requested_model, collected_text, final_finish, final_usage)
                        if is_chat
                        else _synthesize_completion_payload(requested_model, collected_text, final_finish, final_usage)
                    )
                    p_toks, cached_toks, out_toks = _extract_usage_tokens(synth, extracted.prompt_tokens_est)
                    controller.record_miss_completion(
                        namespace=extracted.namespace,
                        doc_key=extracted.doc_id or "",
                        doc_version=extracted.doc_version,
                        doc_int_id=outcome.doc_int_id,
                        query_vec=outcome.query_vec,
                        response_payload=synth,
                        latency_sec=lat,
                        prompt_tokens=p_toks,
                        cached_prompt_tokens=cached_toks,
                        output_tokens=out_toks,
                        query_text=extracted.query_text or "",
                    )

            return StreamingResponse(
                _tee_stream(),
                media_type="text/event-stream",
                headers={
                    "X-ShadowCache-Status": "MISS",
                    "X-ShadowCache-Policy": controller.policy.name,
                    "X-ShadowCache-Doc-ID": extracted.doc_id,
                },
            )

        up_resp = await client.post(endpoint_path, json=payload, headers=fwd_headers)
        lat = time.perf_counter() - t0
        if up_resp.status_code == 200:
            try:
                body = up_resp.json()
                p_toks, cached_toks, out_toks = _extract_usage_tokens(body, extracted.prompt_tokens_est)
                controller.record_miss_completion(
                    namespace=extracted.namespace,
                    doc_key=extracted.doc_id,
                    doc_version=extracted.doc_version,
                    doc_int_id=outcome.doc_int_id,
                    query_vec=outcome.query_vec,
                    response_payload=body,
                    latency_sec=lat,
                    prompt_tokens=p_toks,
                    cached_prompt_tokens=cached_toks,
                    output_tokens=out_toks,
                    query_text=extracted.query_text or "",
                )
            except Exception:
                pass
        return Response(
            content=up_resp.content,
            status_code=up_resp.status_code,
            media_type=up_resp.headers.get("content-type", "application/json"),
            headers={
                "X-ShadowCache-Status": "MISS",
                "X-ShadowCache-Policy": controller.policy.name,
                "X-ShadowCache-Doc-ID": extracted.doc_id,
            },
        )

    async def _stream_passthrough(
        client: httpx.AsyncClient,
        endpoint_path: str,
        payload: dict[str, Any],
        fwd_headers: dict[str, str],
        reason: str,
    ) -> Response:
        req_obj = client.build_request("POST", endpoint_path, json=payload, headers=fwd_headers)
        up_resp = await client.send(req_obj, stream=True)

        async def _iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in up_resp.aiter_bytes():
                    yield chunk
            finally:
                await up_resp.aclose()

        return StreamingResponse(
            _iter(),
            status_code=up_resp.status_code,
            media_type=up_resp.headers.get("content-type", "text/event-stream"),
            headers={
                "X-ShadowCache-Status": "BYPASS",
                "X-ShadowCache-Reason": reason,
                "X-ShadowCache-Policy": controller.policy.name,
            },
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: FastAPIRequest) -> Response:
        return await _handle_openai_endpoint(request, "/v1/chat/completions", is_chat=True)

    @app.post("/v1/completions")
    async def text_completions(request: FastAPIRequest) -> Response:
        return await _handle_openai_endpoint(request, "/v1/completions", is_chat=False)

    @app.get("/v1/models")
    async def list_models(request: FastAPIRequest) -> Response:
        client: httpx.AsyncClient = request.app.state.client
        resp = await client.get("/v1/models", headers=_forward_auth_headers(request))
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @app.post("/admin/invalidate")
    async def admin_invalidate(request: FastAPIRequest) -> JSONResponse:
        body = await request.json()
        removed = controller.invalidate(
            namespace=body.get("namespace"),
            doc_id=body.get("doc_id"),
            doc_version=body.get("doc_version"),
        )
        return JSONResponse({"invalidated": removed, "active_answers": controller.store.active_answer_count()})

    @app.post("/admin/reset")
    async def admin_reset(request: FastAPIRequest) -> JSONResponse:
        body = {}
        try:
            raw = await request.body()
            if raw:
                body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}
        controller.reset(
            policy_name=body.get("policy"),
            semantic_cap=body.get("semantic_cap"),
            prefix_cap=body.get("prefix_cap"),
        )
        return JSONResponse({"status": "reset", "policy": controller.policy.name})

    _ui_file = Path(__file__).resolve().parent / "static" / "ui.html"

    @app.get("/")
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui")

    @app.get("/ui")
    async def serve_ui() -> HTMLResponse:
        return HTMLResponse(_ui_file.read_text(encoding="utf-8"))

    @app.get("/shadowcache/corpus")
    async def get_corpus() -> JSONResponse:
        return JSONResponse({"count": len(corpus_docs), "documents": [d.to_dict() for d in corpus_docs]})

    @app.post("/shadowcache/corpus/upload")
    async def upload_corpus_doc(request: FastAPIRequest) -> JSONResponse:
        body = await request.json()
        raw_id = str(body.get("id") or body.get("title") or "custom_doc").strip()
        doc_id = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in raw_id)[:48] or "custom_doc"
        title = str(body.get("title") or doc_id).strip()[:64]
        dept = str(body.get("department") or "Uploaded").strip()[:32]
        content = str(body.get("body") or "").strip()
        if not content:
            return JSONResponse({"error": "Document body cannot be empty."}, status_code=400)
        doc = CorpusDocument(
            doc_id=doc_id,
            title=title,
            department=dept,
            body=content,
            sample_questions=[
                f"Summarize the key findings and constraints in {title}.",
                f"What operational thresholds or rules are specified in {title}?",
            ],
        )
        # Replace if same doc_id exists, and invalidate stale cached answers for that doc
        replaced = False
        for i, existing in enumerate(corpus_docs):
            if existing.doc_id == doc_id:
                corpus_docs[i] = doc
                replaced = True
                break
        if not replaced:
            corpus_docs.insert(0, doc)
        invalidated = controller.invalidate(doc_id=doc_id)
        return JSONResponse({"document": doc.to_dict(), "replaced": replaced, "invalidated": invalidated})

    @app.get("/shadowcache/slots")
    async def shadowcache_slots() -> JSONResponse:
        return JSONResponse(controller.slots_snapshot())

    @app.get("/shadowcache/stats")
    async def shadowcache_stats() -> JSONResponse:
        return JSONResponse(controller.stats())

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(controller.prometheus_metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "policy": controller.policy.name, "upstream": config.upstream_url})

    return app
