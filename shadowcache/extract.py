"""OpenAI-compatible request context extraction (doc prefix + semantic query)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any


_SPLIT_MARKERS = (
    "\n\nQuestion:",
    "\nQuestion:",
    "\n\nQuery:",
    "\nQuery:",
    "\n\nUser Question:",
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ExtractedRequest:
    namespace: str
    doc_id: str | None
    doc_version: str
    query_text: str | None
    prompt_tokens_est: int
    cacheable: bool
    bypass_reason: str | None = None


def _hash_prefix(prefix_text: str) -> str:
    return hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:24]


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _split_document_and_question(text: str) -> tuple[str, str] | None:
    for marker in _SPLIT_MARKERS:
        idx = text.rfind(marker)
        if idx > 0:
            doc_part = text[:idx].strip()
            q_part = text[idx + len(marker) :].strip()
            if doc_part and q_part:
                return doc_part, q_part
    return None


def extract_request_context(
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    min_prefix_chars: int = 256,
    max_cacheable_temperature: float = 0.25,
) -> ExtractedRequest:
    """Extract (namespace, doc_id, doc_version, query_text, prompt_tokens_est) from an OpenAI payload.

    Priority:
      1. Explicit headers: X-ShadowCache-Doc-ID, X-ShadowCache-Query, X-ShadowCache-Namespace,
         X-ShadowCache-Doc-Version, X-ShadowCache-Bypass.
      2. Automatic extraction from OpenAI 'messages' (chat completions) or 'prompt' (completions).
    """
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    namespace = hdrs.get("x-shadowcache-namespace", "default").strip() or "default"
    doc_version = hdrs.get("x-shadowcache-doc-version", "v1").strip() or "v1"

    if hdrs.get("x-shadowcache-bypass", "").strip().lower() in ("1", "true", "yes"):
        return ExtractedRequest(namespace, None, doc_version, None, 0, False, "header_bypass")

    # Respect high-temperature / multi-choice / tool-calling requests conservatively
    temp = payload.get("temperature")
    if temp is not None:
        try:
            if float(temp) > max_cacheable_temperature:
                return ExtractedRequest(namespace, None, doc_version, None, 0, False, "high_temperature")
        except (TypeError, ValueError):
            pass
    if payload.get("n", 1) not in (1, None):
        return ExtractedRequest(namespace, None, doc_version, None, 0, False, "multi_choice")
    if payload.get("tools") or payload.get("functions"):
        return ExtractedRequest(namespace, None, doc_version, None, 0, False, "tool_calling")

    explicit_doc = hdrs.get("x-shadowcache-doc-id", "").strip() or None
    explicit_query = hdrs.get("x-shadowcache-query", "").strip() or None

    prefix_text = ""
    query_text = explicit_query
    total_chars = 0

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        rendered = [(str(m.get("role", "")), _flatten_content(m.get("content", ""))) for m in messages if isinstance(m, dict)]
        total_chars = sum(len(c) for _, c in rendered)

        sys_parts = [c for r, c in rendered[:-1] if c.strip()]
        last_role, last_content = rendered[-1]
        if last_role == "user":
            split = _split_document_and_question(last_content)
            if split is not None:
                doc_part, q_part = split
                prefix_text = ("\n".join(sys_parts) + "\n" + doc_part).strip() if sys_parts else doc_part
                if query_text is None:
                    query_text = q_part
            elif sys_parts:
                prefix_text = "\n".join(sys_parts).strip()
                if query_text is None:
                    query_text = last_content.strip()
            else:
                if query_text is None:
                    query_text = last_content.strip()
    elif isinstance(payload.get("prompt"), str):
        prompt = payload["prompt"]
        total_chars = len(prompt)
        split = _split_document_and_question(prompt)
        if split is not None:
            prefix_text, q_part = split
            if query_text is None:
                query_text = q_part
        elif query_text is None:
            query_text = prompt.strip()

    prompt_tokens_est = max(1, total_chars // 4)
    doc_id = explicit_doc
    if doc_id is None and len(prefix_text) >= min_prefix_chars:
        doc_id = "doc_" + _hash_prefix(prefix_text)

    if query_text is not None:
        query_text = _WHITESPACE_RE.sub(" ", query_text).strip()

    if not doc_id:
        return ExtractedRequest(namespace, None, doc_version, query_text, prompt_tokens_est, False, "no_shared_prefix")
    if not query_text:
        return ExtractedRequest(namespace, doc_id, doc_version, None, prompt_tokens_est, False, "empty_query")

    return ExtractedRequest(
        namespace=namespace,
        doc_id=doc_id,
        doc_version=doc_version,
        query_text=query_text,
        prompt_tokens_est=prompt_tokens_est,
        cacheable=True,
        bypass_reason=None,
    )
