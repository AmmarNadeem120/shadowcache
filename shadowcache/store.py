"""Document- and namespace-scoped semantic vector store with strict zero-resurrection enforcement.

Key invariants:
  1. Active cached responses live in _answers and are PHYSICALLY deleted on eviction,
     TTL expiry, or document invalidation, making answer resurrection impossible.
  2. Cluster centroids (_centroids) store only lightweight (doc_int_id, vec) metadata
     bounded to active + rolling-window keys (never answer payloads).
  3. Uses FAISS IndexFlatIP per document when faiss-cpu is installed and requested,
     with an exact vectorized NumPy inner-product fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


@dataclass(slots=True)
class CachedAnswer:
    key_id: int
    doc_int_id: int
    doc_key: str
    namespace: str
    doc_version: str
    query_vec: np.ndarray
    response_payload: dict[str, Any]
    created_at: float
    expires_at: float | None = None
    query_preview: str = ""


@dataclass(slots=True)
class LookupHit:
    key_id: int
    similarity: float
    answer: CachedAnswer


class SemanticVectorStore:
    """Thread-external (caller-locked) vector semantic store with FAISS or NumPy search."""

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        backend: str = "auto",
        entry_ttl_sec: float = 0.0,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.entry_ttl_sec = max(0.0, float(entry_ttl_sec))
        if backend == "faiss" and not HAS_FAISS:
            raise RuntimeError("vector_backend='faiss' requested, but faiss is not installed.")
        self.use_faiss = (backend == "faiss") or (backend == "auto" and HAS_FAISS)

        # Stable bidirectional mapping for (namespace, doc_id, doc_version) -> int32 doc_int_id
        self._doc_to_int: dict[tuple[str, str, str], int] = {}
        self._int_to_doc: dict[int, tuple[str, str, str]] = {}
        self._next_doc_int = 1

        # Active cached answers ONLY (strictly <= semantic_cap after prune)
        self._answers: dict[int, CachedAnswer] = {}
        # Lightweight cluster centroids for rolling-window identity matching (zero answer storage)
        self._centroids: dict[int, tuple[int, np.ndarray]] = {}
        # Per-document index over active answer key_ids
        self._doc_active_keys: dict[int, list[int]] = {}
        self._doc_faiss_dirty: set[int] = set()
        self._doc_faiss_index: dict[int, tuple[Any, list[int]]] = {}
        self._next_key_id = 1

    @property
    def backend_name(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def clear(self) -> None:
        self._doc_to_int.clear()
        self._int_to_doc.clear()
        self._next_doc_int = 1
        self._answers.clear()
        self._centroids.clear()
        self._doc_active_keys.clear()
        self._doc_faiss_dirty.clear()
        self._doc_faiss_index.clear()
        self._next_key_id = 1

    def get_or_create_doc_int(self, namespace: str, doc_key: str, doc_version: str = "v1") -> int:
        token = (namespace, doc_key, doc_version)
        existing = self._doc_to_int.get(token)
        if existing is not None:
            return existing
        doc_int = self._next_doc_int
        self._next_doc_int += 1
        self._doc_to_int[token] = doc_int
        self._int_to_doc[doc_int] = token
        return doc_int

    def lookup(
        self,
        doc_int_id: int,
        query_vec: np.ndarray,
        active_keys: set[int],
        now: float | None = None,
    ) -> LookupHit | None:
        """Search active cached answers for doc_int_id with cosine similarity >= threshold."""
        cand_keys = self._doc_active_keys.get(doc_int_id)
        if not cand_keys:
            return None
        ts = time.monotonic() if now is None else now

        # Purge any expired entries for this doc lazily before scoring
        expired: list[int] = []
        for k in cand_keys:
            ans = self._answers.get(k)
            if ans is None or (ans.expires_at is not None and ts >= ans.expires_at):
                expired.append(k)
        if expired:
            for k in expired:
                self._remove_answer_internal(k)
            cand_keys = self._doc_active_keys.get(doc_int_id)
            if not cand_keys:
                return None

        if self.use_faiss:
            return self._lookup_faiss(doc_int_id, query_vec, active_keys)
        return self._lookup_numpy(cand_keys, query_vec, active_keys)

    def _lookup_numpy(
        self,
        cand_keys: list[int],
        query_vec: np.ndarray,
        active_keys: set[int],
    ) -> LookupHit | None:
        valid_keys = [k for k in cand_keys if k in active_keys and k in self._answers]
        if not valid_keys:
            return None
        mat = np.stack([self._answers[k].query_vec for k in valid_keys], axis=0)
        sims = mat @ query_vec
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        if best_sim >= self.similarity_threshold:
            k = valid_keys[best_i]
            return LookupHit(key_id=k, similarity=best_sim, answer=self._answers[k])
        return None

    def _rebuild_faiss_for_doc(self, doc_int_id: int) -> None:
        assert faiss is not None
        keys = [k for k in self._doc_active_keys.get(doc_int_id, []) if k in self._answers]
        if not keys:
            self._doc_faiss_index.pop(doc_int_id, None)
            self._doc_faiss_dirty.discard(doc_int_id)
            return
        mat = np.ascontiguousarray(
            np.stack([self._answers[k].query_vec for k in keys], axis=0),
            dtype=np.float32,
        )
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        self._doc_faiss_index[doc_int_id] = (index, keys)
        self._doc_faiss_dirty.discard(doc_int_id)

    def _lookup_faiss(
        self,
        doc_int_id: int,
        query_vec: np.ndarray,
        active_keys: set[int],
    ) -> LookupHit | None:
        if doc_int_id in self._doc_faiss_dirty or doc_int_id not in self._doc_faiss_index:
            self._rebuild_faiss_for_doc(doc_int_id)
        entry = self._doc_faiss_index.get(doc_int_id)
        if entry is None:
            return None
        index, keys = entry
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k_search = min(len(keys), 4)
        scores, idxs = index.search(q, k_search)
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            sim = float(score)
            if sim < self.similarity_threshold:
                break
            kid = keys[int(idx)]
            if kid in active_keys and kid in self._answers:
                return LookupHit(key_id=kid, similarity=sim, answer=self._answers[kid])
        return None

    def match_or_create_cluster_id(self, doc_int_id: int, query_vec: np.ndarray) -> int:
        """Assign an integer semantic cluster key_id for rolling-window frequency tracking."""
        best_kid: int | None = None
        best_sim = -1.0
        for kid, (d_id, cvec) in self._centroids.items():
            if d_id != doc_int_id:
                continue
            sim = float(np.dot(query_vec, cvec))
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_kid = kid
        if best_kid is not None:
            return best_kid
        kid = self._next_key_id
        self._next_key_id += 1
        self._centroids[kid] = (doc_int_id, query_vec)
        return kid

    def put_answer(
        self,
        key_id: int,
        doc_int_id: int,
        namespace: str,
        doc_key: str,
        doc_version: str,
        query_vec: np.ndarray,
        response_payload: dict[str, Any],
        now: float | None = None,
        query_preview: str = "",
    ) -> None:
        """Store an active answer payload for an admitted key_id."""
        ts = time.monotonic() if now is None else now
        exp = (ts + self.entry_ttl_sec) if self.entry_ttl_sec > 0.0 else None
        is_new = key_id not in self._answers
        self._answers[key_id] = CachedAnswer(
            key_id=key_id,
            doc_int_id=doc_int_id,
            doc_key=doc_key,
            namespace=namespace,
            doc_version=doc_version,
            query_vec=query_vec,
            response_payload=response_payload,
            created_at=ts,
            expires_at=exp,
            query_preview=query_preview[:160],
        )
        self._centroids[key_id] = (doc_int_id, query_vec)
        if is_new:
            self._doc_active_keys.setdefault(doc_int_id, []).append(key_id)
        if self.use_faiss:
            self._doc_faiss_dirty.add(doc_int_id)

    def _remove_answer_internal(self, key_id: int) -> None:
        ans = self._answers.pop(key_id, None)
        if ans is None:
            return
        d_keys = self._doc_active_keys.get(ans.doc_int_id)
        if d_keys is not None:
            try:
                d_keys.remove(key_id)
            except ValueError:
                pass
            if not d_keys:
                self._doc_active_keys.pop(ans.doc_int_id, None)
                self._doc_faiss_index.pop(ans.doc_int_id, None)
                self._doc_faiss_dirty.discard(ans.doc_int_id)
            elif self.use_faiss:
                self._doc_faiss_dirty.add(ans.doc_int_id)

    def prune_inactive(self, active_keys: set[int], window_keys: set[int] | None = None) -> int:
        """Physically delete evicted answers and stale centroids (zero-resurrection invariant)."""
        removed = 0
        for k in list(self._answers.keys()):
            if k not in active_keys:
                self._remove_answer_internal(k)
                removed += 1
        keep_centroids = active_keys if window_keys is None else (active_keys | window_keys)
        for k in list(self._centroids.keys()):
            if k not in keep_centroids:
                del self._centroids[k]
        return removed

    def invalidate(
        self,
        namespace: str | None = None,
        doc_key: str | None = None,
        doc_version: str | None = None,
    ) -> list[int]:
        """Invalidate matching cached answers (e.g. on document edit). Returns removed key_ids."""
        removed_keys: list[int] = []
        for k, ans in list(self._answers.items()):
            if namespace is not None and ans.namespace != namespace:
                continue
            if doc_key is not None and ans.doc_key != doc_key:
                continue
            if doc_version is not None and ans.doc_version != doc_version:
                continue
            self._remove_answer_internal(k)
            self._centroids.pop(k, None)
            removed_keys.append(k)
        return removed_keys

    def active_answer_count(self) -> int:
        return len(self._answers)

    def active_centroid_count(self) -> int:
        return len(self._centroids)

    def doc_label_for_int(self, doc_int_id: int) -> str:
        tok = self._int_to_doc.get(doc_int_id)
        return tok[1] if tok else f"doc_{doc_int_id}"

    def snapshot_active_answers(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        out: list[dict[str, Any]] = []
        for k, ans in self._answers.items():
            out.append(
                {
                    "key_id": k,
                    "doc_int_id": ans.doc_int_id,
                    "doc_id": ans.doc_key,
                    "namespace": ans.namespace,
                    "doc_version": ans.doc_version,
                    "query_preview": ans.query_preview,
                    "age_sec": round(max(0.0, now - ans.created_at), 1),
                }
            )
        return out
