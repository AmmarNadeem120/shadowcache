"""CPU-pinned semantic query embedders with bounded LRU caching."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import re
import threading
from typing import Protocol

import numpy as np


_STOPWORDS = frozenset(
    {"based", "on", "this", "document", "paper", "from", "according", "to", "the", "a", "an", "in", "of", "for"}
)
_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def encode(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Fast deterministic bag-of-tokens L2-normalized embedder for offline tests & benchmarks."""

    def __init__(self, dim: int = 256, max_cache: int = 8192) -> None:
        self.dim = dim
        self.max_cache = max(1, max_cache)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def encode(self, text: str) -> np.ndarray:
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached

        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _WORD_RE.findall(text.lower())
        for tok in tokens:
            if tok in _STOPWORDS:
                continue
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 3.0 if (tok.isdigit() or tok.startswith("uniq")) else 1.0
            vec[bucket] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm

        with self._lock:
            self._cache[text] = vec
            if len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
        return vec


class SentenceTransformerEmbedder:
    """CPU-pinned SentenceTransformer embedder (default: all-MiniLM-L6-v2)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        max_cache: int = 8192,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self.max_cache = max(1, max_cache)
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def encode(self, text: str) -> np.ndarray:
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached

        with self._lock:
            # Double-check inside lock before running model forward pass
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached
            raw = self._model.encode([text], normalize_embeddings=True)[0]
            vec = np.asarray(raw, dtype=np.float32)
            self._cache[text] = vec
            if len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
            return vec


def build_embedder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    use_mock: bool = False,
    max_cache: int = 8192,
) -> Embedder:
    if use_mock:
        return HashEmbedder(max_cache=max_cache)
    return SentenceTransformerEmbedder(model_name=model_name, device="cpu", max_cache=max_cache)
