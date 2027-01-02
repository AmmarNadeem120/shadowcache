"""Online ShadowCache eviction policies and thread-safe serving controller."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from typing import Any

import numpy as np

from .config import ShadowCacheConfig
from .embedder import Embedder, build_embedder
from .kernel import (
    HAS_NUMBA,
    PrefixCacheLRU,
    ReplayEvent,
    eval_cache_set_ring_jit,
    evaluate_direct_ring_jit,
    evaluate_full_ring_jit,
    evaluate_sampled_ring_jit,
    warmup_jit_kernels,
)
from .store import LookupHit, SemanticVectorStore
from .telemetry import DampedPhysicsCalibrator, VLLMMetricsSnapshot, scrape_vllm_metrics


class RollingWindow:
    """Fixed-size ring buffer of recent requests for zero-copy Numba counterfactual replay."""

    def __init__(self, max_len: int = 512) -> None:
        self.max_len = max_len
        self._docs = np.empty(max_len, dtype=np.int32)
        self._keys = np.empty(max_len, dtype=np.int32)
        self._P = np.empty(max_len, dtype=np.float64)
        self._R = np.empty(max_len, dtype=np.float64)
        self._write_idx = 0
        self._size = 0
        self.key_counts: Counter[int] = Counter()
        self.key_to_doc: dict[int, int] = {}
        self.doc_recurring_counts: Counter[int] = Counter()

    def clear(self) -> None:
        self._write_idx = 0
        self._size = 0
        self.key_counts.clear()
        self.key_to_doc.clear()
        self.doc_recurring_counts.clear()

    def append(self, event: ReplayEvent) -> None:
        if self._size == self.max_len:
            old_key = int(self._keys[self._write_idx])
            old_doc = int(self._docs[self._write_idx])
            prev_old = self.key_counts[old_key]
            new_old = prev_old - 1
            if new_old <= 0:
                del self.key_counts[old_key]
                self.key_to_doc.pop(old_key, None)
            else:
                self.key_counts[old_key] = new_old
            if prev_old >= 3:
                self.doc_recurring_counts[old_doc] -= 1
            elif prev_old == 2:
                self.doc_recurring_counts[old_doc] -= 2
            if self.doc_recurring_counts.get(old_doc, 0) <= 0:
                self.doc_recurring_counts.pop(old_doc, None)
        else:
            self._size += 1

        self._docs[self._write_idx] = event.document_id
        self._keys[self._write_idx] = event.key_id
        self._P[self._write_idx] = event.prefix_cost
        self._R[self._write_idx] = event.base_cost

        prev_new = self.key_counts.get(event.key_id, 0)
        new_cnt = prev_new + 1
        self.key_counts[event.key_id] = new_cnt
        self.key_to_doc[event.key_id] = event.document_id
        if new_cnt == 2:
            self.doc_recurring_counts[event.document_id] += 2
        elif new_cnt > 2:
            self.doc_recurring_counts[event.document_id] += 1

        self._write_idx = (self._write_idx + 1) % self.max_len

    def ring_view(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        start_idx = self._write_idx if self._size == self.max_len else 0
        return self._docs, self._keys, self._P, self._R, start_idx, self._size

    def snapshot_chronological(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return an owned chronological copy safe to pass to a background replay thread."""
        if self._size == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            return empty_i, empty_i, empty_f, empty_f
        if self._size < self.max_len:
            n = self._size
            return (
                self._docs[:n].copy(),
                self._keys[:n].copy(),
                self._P[:n].copy(),
                self._R[:n].copy(),
            )
        idx = self._write_idx
        if idx == 0:
            return self._docs.copy(), self._keys.copy(), self._P.copy(), self._R.copy()
        return (
            np.concatenate((self._docs[idx:], self._docs[:idx])),
            np.concatenate((self._keys[idx:], self._keys[:idx])),
            np.concatenate((self._P[idx:], self._P[:idx])),
            np.concatenate((self._R[idx:], self._R[:idx])),
        )

    def __len__(self) -> int:
        return self._size


class BaseEvictionPolicy:
    """Base interface for online semantic cache admission and eviction."""

    name: str = "base"

    def __init__(self, semantic_cap: int, prefix_cap: int, window_size: int = 512, seed: int = 42) -> None:
        self.semantic_cap = semantic_cap
        self.prefix_cap = prefix_cap
        self.window_size = window_size
        self.rng = np.random.default_rng(seed)
        self.cache: OrderedDict[int, int] = OrderedDict()  # key_id -> doc_int_id
        self.window = RollingWindow(window_size)
        self.decisions_made: int = 0
        self.swaps_made: int = 0
        self.optimizer_time_sec: float = 0.0

    def clear(self) -> None:
        self.cache.clear()
        self.window.clear()
        self.decisions_made = 0
        self.swaps_made = 0
        self.optimizer_time_sec = 0.0

    def remove_keys(self, keys: list[int]) -> None:
        for k in keys:
            self.cache.pop(k, None)

    def on_hit(self, event: ReplayEvent) -> None:
        self.window.append(event)
        if event.key_id in self.cache:
            self.cache.move_to_end(event.key_id)

    def on_miss(self, event: ReplayEvent) -> tuple[bool, int | None]:
        """Process a miss; returns (admitted, evicted_key_id)."""
        self.window.append(event)
        if self.semantic_cap <= 0:
            return False, None
        if event.key_id in self.cache:
            self.cache.move_to_end(event.key_id)
            return True, None
        if len(self.cache) < self.semantic_cap:
            self.cache[event.key_id] = event.document_id
            return True, None
        t0 = time.perf_counter()
        self.decisions_made += 1
        victim = self._select_victim_full(event)
        self.optimizer_time_sec += time.perf_counter() - t0
        if victim is not None and victim in self.cache:
            del self.cache[victim]
            self.cache[event.key_id] = event.document_id
            self.swaps_made += 1
            return True, victim
        return False, None

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        raise NotImplementedError

    def doc_distribution(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for d in self.cache.values():
            counts[d] = counts.get(d, 0) + 1
        return counts


class BypassPolicy(BaseEvictionPolicy):
    name = "bypass"

    def __init__(self, semantic_cap: int, prefix_cap: int, window_size: int = 512, seed: int = 42) -> None:
        super().__init__(0, prefix_cap, window_size, seed)

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        return None


class LRUPolicy(BaseEvictionPolicy):
    name = "lru"

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        return next(iter(self.cache.keys()), None)


class LFUPolicy(BaseEvictionPolicy):
    name = "lfu"

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        counts = self.window.key_counts
        cand_freq = counts.get(event.key_id, 0)
        min_key = None
        min_freq = 10**9
        for k in self.cache:
            f = counts.get(k, 0)
            if f < min_freq:
                min_freq = f
                min_key = k
        if min_key is not None and cand_freq > min_freq:
            return min_key
        return None


class StaticConcentrationPolicy(BaseEvictionPolicy):
    name = "static_concentration"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 42,
        questions_per_doc: int = 4,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.questions_per_doc = max(1, questions_per_doc)
        self.target_doc_count = max(1, (semantic_cap + self.questions_per_doc - 1) // self.questions_per_doc)

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        counts = self.window.key_counts
        cand_freq = counts.get(event.key_id, 0)
        if cand_freq <= 1 and not any(counts.get(k, 0) == 0 for k in self.cache):
            return None
        doc_counts = self.window.doc_recurring_counts
        ranked = sorted(doc_counts.keys(), key=lambda d: (doc_counts[d] // 4, -d), reverse=True)
        targets = set(ranked[: self.target_doc_count])
        cand_tuple = (1 if event.document_id in targets else 0, cand_freq)

        min_key = None
        min_tuple = (2, 10**9)
        for k, d in self.cache.items():
            t = (1 if d in targets else 0, counts.get(k, 0))
            if t < min_tuple:
                min_tuple = t
                min_key = k
        if min_key is not None and cand_tuple > min_tuple:
            return min_key
        return None


class DocumentLFUPolicy(BaseEvictionPolicy):
    name = "doc_lfu"

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        counts = self.window.key_counts
        doc_counts = self.window.doc_recurring_counts
        cand_freq = counts.get(event.key_id, 0)
        has_stale = any(counts.get(k, 0) == 0 for k in self.cache)
        if cand_freq <= 1 and not has_stale:
            return None

        cand_tuple = (doc_counts.get(event.document_id, 0), cand_freq)
        min_key = None
        min_tuple = (10**9, 10**9)
        for k, d in self.cache.items():
            kf = counts.get(k, 0)
            ds = -1 if kf == 0 else doc_counts.get(d, 0)
            t = (ds, kf)
            if t < min_tuple:
                min_tuple = t
                min_key = k
        if min_key is not None and cand_tuple > min_tuple:
            return min_key
        return None


class DirectOnlyPolicy(BaseEvictionPolicy):
    name = "direct_only"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 42,
        eval_interval: int = 1,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.eval_interval = max(1, eval_interval)
        self._miss_counter = 0

    def clear(self) -> None:
        super().clear()
        self._miss_counter = 0

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        self._miss_counter += 1
        if self.eval_interval > 1 and (self._miss_counter % self.eval_interval != 0):
            return None
        cache_keys_list = list(self.cache.keys())
        r_docs, r_keys, r_ps, r_rs, start_idx, size = self.window.ring_view()
        if size <= 0 or not cache_keys_list:
            return None
        cache_arr = np.asarray(cache_keys_list, dtype=np.int32)
        _, direct_cand, direct_evict = evaluate_direct_ring_jit(
            r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, int(event.key_id), self.prefix_cap
        )
        min_idx = int(np.argmin(direct_evict))
        if direct_cand > float(direct_evict[min_idx]) + 1e-9:
            return cache_keys_list[min_idx]
        return None


class ShadowCachePolicy(BaseEvictionPolicy):
    """Full ShadowCache (Version C): Coordinated Counterfactual Eviction Policy.

    Combines:
      - O(W log B + kW) splinter-aware sampled counterfactual replay (exact for B <= sample_k)
      - Strictly online recurring-query admission gate
      - Window-mean variance-scaled hysteresis margin: gamma * mean(P) * sqrt(W / (32 * B))
      - Optional zero-resurrection planned document migration & split-window recency guard
    """

    name = "shadowcache"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 42,
        margin_p_mult: float = 1.0,
        enable_block_swaps: bool = False,
        require_recent_nonharm: bool = False,
        eval_interval: int = 1,
        sample_k: int | None = 16,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.margin_p_mult = float(margin_p_mult)
        self.enable_block_swaps = bool(enable_block_swaps)
        self.require_recent_nonharm = bool(require_recent_nonharm)
        self.eval_interval = max(1, int(eval_interval))
        self.sample_k = None if (sample_k is None or sample_k <= 0) else int(sample_k)
        self._miss_counter = 0
        self._migration_plan: tuple[int, int, int] | None = None

    def clear(self) -> None:
        super().clear()
        self._miss_counter = 0
        self._migration_plan = None

    def evaluate_from_snapshot(
        self,
        event: ReplayEvent,
        r_docs: np.ndarray,
        r_keys: np.ndarray,
        r_ps: np.ndarray,
        r_rs: np.ndarray,
        start_idx: int,
        size: int,
        cache_snapshot: dict[int, int],
        win_counts: dict[int, int],
        key_to_doc: dict[int, int],
    ) -> tuple[int | None, tuple[int, int] | None]:
        """Pure snapshot evaluation safe to execute off the critical path in a worker thread."""
        if size <= 0 or not cache_snapshot:
            return None, None
        mean_p = float(np.mean(r_ps[:size])) if size < r_ps.shape[0] else float(np.mean(r_ps))
        mean_r = float(np.mean(r_rs[:size])) if size < r_rs.shape[0] else float(np.mean(r_rs))
        cand_freq = win_counts.get(event.key_id, 0)
        # Proposition 1 boundary guard: when P < R (decode/reasoning-dominated), fall back to O(1) LFU
        if mean_p < mean_r:
            min_key = None
            min_freq = 10**9
            for k in cache_snapshot:
                f = win_counts.get(k, 0)
                if f < min_freq:
                    min_freq = f
                    min_key = k
            if min_key is not None and cand_freq > min_freq:
                return min_key, None
            return None, None
        has_stale = any(win_counts.get(k, 0) == 0 for k in cache_snapshot)
        if cand_freq <= 1 and not has_stale:
            return None, None

        cache_keys_list = list(cache_snapshot.keys())
        cache_arr = np.asarray(cache_keys_list, dtype=np.int32)
        best_action: tuple[str, int, int | None, np.ndarray] | None = None

        if self.sample_k is not None and len(cache_keys_list) > self.sample_k:
            sorted_keys = sorted(cache_keys_list)
            key_to_slot = {k: i for i, k in enumerate(sorted_keys)}
            by_doc_slots: dict[int, list[int]] = {}
            for k in sorted_keys:
                by_doc_slots.setdefault(cache_snapshot[k], []).append(k)

            chosen_keys: list[int] = []
            chosen_set: set[int] = set()
            doc_order = sorted(
                by_doc_slots.items(),
                key=lambda item: (len(item[1]), sum(win_counts.get(k, 0) for k in item[1]), item[0]),
            )
            half_budget = max(1, self.sample_k // 2)
            for _, d_keys in doc_order:
                if len(chosen_keys) >= half_budget:
                    break
                coldest_k = min(d_keys, key=lambda k: (win_counts.get(k, 0), k))
                chosen_keys.append(coldest_k)
                chosen_set.add(coldest_k)
            if len(chosen_keys) < self.sample_k:
                rest = sorted(
                    (k for k in sorted_keys if k not in chosen_set),
                    key=lambda k: (win_counts.get(k, 0), k),
                )
                for k in rest[: self.sample_k - len(chosen_keys)]:
                    chosen_keys.append(k)
                    chosen_set.add(k)

            sorted_arr = np.asarray(sorted_keys, dtype=np.int32)
            cand_slots = np.asarray([key_to_slot[k] for k in chosen_keys], dtype=np.int32)
            baseline_cost, sampled_costs = evaluate_sampled_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, sorted_arr, cand_slots, int(event.key_id), self.prefix_cap
            )
            best_pos = int(np.argmin(sampled_costs))
            best_cost = float(sampled_costs[best_pos])
            if best_cost < baseline_cost:
                victim_k = chosen_keys[best_pos]
                single_arr = np.asarray(
                    [k for k in cache_keys_list if k != victim_k] + [int(event.key_id)],
                    dtype=np.int32,
                )
                best_action = ("single", victim_k, None, single_arr)
        else:
            baseline_cost, _, _, full_costs = evaluate_full_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, int(event.key_id), self.prefix_cap
            )
            best_idx = int(np.argmin(full_costs))
            best_cost = float(full_costs[best_idx])
            if best_cost < baseline_cost:
                victim_k = cache_keys_list[best_idx]
                single_arr = np.asarray(
                    [k for i, k in enumerate(cache_keys_list) if i != best_idx] + [int(event.key_id)],
                    dtype=np.int32,
                )
                best_action = ("single", victim_k, None, single_arr)

        if self.enable_block_swaps and cand_freq >= 2:
            d_in = event.document_id
            in_win = [
                k
                for k, cnt in win_counts.items()
                if cnt >= 2 and key_to_doc.get(k) == d_in and k not in cache_snapshot
            ]
            in_win.sort(key=lambda k: win_counts.get(k, 0), reverse=True)
            if event.key_id not in in_win:
                in_win.insert(0, event.key_id)
            if len(in_win) >= 2:
                by_doc: dict[int, list[int]] = {}
                for k, d in cache_snapshot.items():
                    if d != d_in:
                        by_doc.setdefault(d, []).append(k)
                for d_out, out_keys in by_doc.items():
                    out_sorted = sorted(out_keys, key=lambda k: win_counts.get(k, 0))
                    swap_n = min(len(in_win), len(out_sorted))
                    if swap_n < 2:
                        continue
                    evict_set = set(out_sorted[:swap_n])
                    target_keys = [k for k in cache_keys_list if k not in evict_set] + in_win[:swap_n]
                    target_arr = np.asarray(target_keys, dtype=np.int32)
                    blk_cost, _, _ = eval_cache_set_ring_jit(
                        r_docs, r_keys, r_ps, r_rs, start_idx, size, target_arr, self.prefix_cap
                    )
                    if blk_cost < best_cost:
                        best_cost = float(blk_cost)
                        best_action = ("plan", out_sorted[0], d_out, target_arr)

        scale = float(np.sqrt(max(size, 1) / max(32.0 * max(self.semantic_cap, 1), 1.0)))
        threshold = self.margin_p_mult * max(mean_p, mean_r) * scale
        if best_action is None or (baseline_cost - best_cost) <= threshold:
            return None, None

        kind, victim_k, plan_d_out, check_arr = best_action
        min_recent = min(256, max(64, self.window_size // 2))
        if self.require_recent_nonharm and size >= min_recent:
            half = size // 2
            buf_len = r_docs.shape[0]
            recent_start = (start_idx + (size - half)) % buf_len
            base_recent, _, _ = eval_cache_set_ring_jit(
                r_docs, r_keys, r_ps, r_rs, recent_start, half, cache_arr, self.prefix_cap
            )
            cand_recent, _, _ = eval_cache_set_ring_jit(
                r_docs, r_keys, r_ps, r_rs, recent_start, half, check_arr, self.prefix_cap
            )
            if cand_recent > base_recent:
                return None, None

        plan_pair = (event.document_id, plan_d_out) if (kind == "plan" and plan_d_out is not None) else None
        return victim_k, plan_pair

    def _select_victim_full(self, event: ReplayEvent) -> int | None:
        self._miss_counter += 1
        win_counts = self.window.key_counts
        cand_freq = win_counts.get(event.key_id, 0)
        has_stale = any(win_counts.get(k, 0) == 0 for k in self.cache)

        if self.enable_block_swaps and self._migration_plan is not None:
            plan_in, plan_out, exp_miss = self._migration_plan
            out_keys = [k for k, d in self.cache.items() if d == plan_out]
            if self._miss_counter > exp_miss or not out_keys:
                self._migration_plan = None
            elif event.document_id == plan_in and (cand_freq >= 2 or has_stale):
                victim = min(out_keys, key=lambda k: win_counts.get(k, 0))
                if len(out_keys) <= 1:
                    self._migration_plan = None
                return victim

        r_docs, r_keys, r_ps, r_rs, start_idx, size = self.window.ring_view()
        if size > 0:
            mp = float(np.mean(r_ps[:size])) if size < r_ps.shape[0] else float(np.mean(r_ps))
            mr = float(np.mean(r_rs[:size])) if size < r_rs.shape[0] else float(np.mean(r_rs))
            if mp < mr:
                min_key = min(self.cache, key=lambda k: win_counts.get(k, 0))
                return min_key if cand_freq > win_counts.get(min_key, 0) else None

        if self.eval_interval > 1 and (self._miss_counter % self.eval_interval != 0):
            return None
        victim, plan_pair = self.evaluate_from_snapshot(
            event=event,
            r_docs=r_docs,
            r_keys=r_keys,
            r_ps=r_ps,
            r_rs=r_rs,
            start_idx=start_idx,
            size=size,
            cache_snapshot=dict(self.cache),
            win_counts=dict(win_counts),
            key_to_doc=dict(self.window.key_to_doc),
        )
        if plan_pair is not None:
            d_in, d_out = plan_pair
            self._migration_plan = (d_in, d_out, self._miss_counter + max(64, self.window_size // 2))
        return victim


def build_policy(cfg: ShadowCacheConfig) -> BaseEvictionPolicy:
    if cfg.policy == "bypass":
        return BypassPolicy(0, cfg.prefix_cap, cfg.window_size, cfg.seed)
    if cfg.policy == "lru":
        return LRUPolicy(cfg.semantic_cap, cfg.prefix_cap, cfg.window_size, cfg.seed)
    if cfg.policy == "lfu":
        return LFUPolicy(cfg.semantic_cap, cfg.prefix_cap, cfg.window_size, cfg.seed)
    if cfg.policy == "static_concentration":
        return StaticConcentrationPolicy(
            cfg.semantic_cap, cfg.prefix_cap, cfg.window_size, cfg.seed, cfg.questions_per_doc
        )
    if cfg.policy == "doc_lfu":
        return DocumentLFUPolicy(cfg.semantic_cap, cfg.prefix_cap, cfg.window_size, cfg.seed)
    if cfg.policy == "direct_only":
        return DirectOnlyPolicy(
            cfg.semantic_cap, cfg.prefix_cap, cfg.window_size, cfg.seed, cfg.eval_interval
        )
    if cfg.policy == "shadowcache":
        return ShadowCachePolicy(
            semantic_cap=cfg.semantic_cap,
            prefix_cap=cfg.prefix_cap,
            window_size=cfg.window_size,
            seed=cfg.seed,
            margin_p_mult=cfg.margin_p_mult,
            enable_block_swaps=cfg.enable_block_swaps,
            require_recent_nonharm=cfg.require_recent_nonharm,
            eval_interval=cfg.eval_interval,
            sample_k=cfg.sample_k,
        )
    raise ValueError(f"Unknown policy: {cfg.policy}")


def compute_hhi(doc_counts: dict[int, int]) -> float:
    total = sum(doc_counts.values())
    if total == 0:
        return 0.0
    return sum((c / total) ** 2 for c in doc_counts.values())


@dataclass(slots=True)
class LookupOutcome:
    hit: bool
    doc_int_id: int
    query_vec: np.ndarray
    lookup_hit: LookupHit | None = None


class ShadowCacheController:
    """Thread-safe production coordinator combining vector store, counterfactual policy,
    damped (P, R) physics calibrator, and optional off-critical-path async replay.
    """

    def __init__(self, config: ShadowCacheConfig, embedder: Embedder | None = None) -> None:
        config.validate()
        self.config = config
        self.embedder = embedder or build_embedder(
            model_name=config.embedder_model,
            use_mock=config.use_mock_embedder,
            max_cache=config.max_embed_cache,
        )
        self.store = SemanticVectorStore(
            similarity_threshold=config.similarity_threshold,
            backend=config.vector_backend,
            entry_ttl_sec=config.entry_ttl_sec,
        )
        self.policy = build_policy(config)
        self.shadow_prefix = PrefixCacheLRU(config.prefix_cap)
        self.calibrator = DampedPhysicsCalibrator(
            auto_calibrate=config.auto_calibrate_pr,
            default_p_per_1k=config.default_p_per_1k,
            default_r=config.default_r,
            ema_min_alpha=config.ema_min_alpha,
        )
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadowcache-replay")
        self._bg_pending = 0
        self._last_vllm_metrics: VLLMMetricsSnapshot | None = None

        # Runtime counters
        self.total_requests: int = 0
        self.bypassed_requests: int = 0
        self.semantic_hits: int = 0
        self.semantic_misses: int = 0
        self.observed_prefix_hits: int = 0
        self.observed_prefix_misses: int = 0
        self.invalidations: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cached_kv_tokens: int = 0
        self.total_uncached_prefill_tokens: int = 0
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=40)

        if config.policy in ("shadowcache", "direct_only"):
            warmup_jit_kernels()

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)

    def reset(self, policy_name: str | None = None, semantic_cap: int | None = None, prefix_cap: int | None = None) -> None:
        """Reset all cache state, optionally switching policy/capacities cleanly between benchmarks."""
        self._executor.shutdown(wait=True, cancel_futures=False)
        with self._lock:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadowcache-replay")
            self._bg_pending = 0
            if policy_name is not None:
                self.config.policy = policy_name
            if semantic_cap is not None:
                self.config.semantic_cap = int(semantic_cap)
            if prefix_cap is not None:
                self.config.prefix_cap = int(prefix_cap)
            self.config.validate()
            self.store.clear()
            self.policy = build_policy(self.config)
            self.shadow_prefix = PrefixCacheLRU(self.config.prefix_cap)
            self.calibrator.reset()
            self.total_requests = 0
            self.bypassed_requests = 0
            self.semantic_hits = 0
            self.semantic_misses = 0
            self.observed_prefix_hits = 0
            self.observed_prefix_misses = 0
            self.invalidations = 0
            self.recent_events.clear()
            if self.config.policy in ("shadowcache", "direct_only"):
                warmup_jit_kernels()

    def record_bypass(self) -> None:
        with self._lock:
            self.total_requests += 1
            self.bypassed_requests += 1

    def lookup(
        self,
        namespace: str,
        doc_key: str,
        doc_version: str,
        query_text: str,
        prompt_tokens_est: int,
    ) -> LookupOutcome:
        """Embed query and check active semantic cache (returns immediately on hit)."""
        if self.config.policy == "bypass" or self.config.semantic_cap == 0:
            with self._lock:
                self.total_requests += 1
                doc_int_id = self.store.get_or_create_doc_int(namespace, doc_key, doc_version)
            return LookupOutcome(hit=False, doc_int_id=doc_int_id, query_vec=np.zeros(1, dtype=np.float32))

        q_vec = self.embedder.encode(query_text)
        with self._lock:
            self.total_requests += 1
            doc_int_id = self.store.get_or_create_doc_int(namespace, doc_key, doc_version)
            active_keys = set(self.policy.cache.keys())
            hit = self.store.lookup(doc_int_id, q_vec, active_keys) if active_keys else None
            if hit is not None:
                p_est, r_est = self.calibrator.estimate_pr(prompt_tokens_est)
                ev = ReplayEvent(
                    document_id=doc_int_id,
                    key_id=hit.key_id,
                    prefix_cost=p_est,
                    base_cost=r_est,
                    input_tokens=prompt_tokens_est,
                    timestamp=time.monotonic(),
                )
                self.policy.on_hit(ev)
                self.semantic_hits += 1
                self.recent_events.appendleft(
                    {
                        "ts": round(time.time(), 2),
                        "doc_id": doc_key,
                        "query": query_text[:110],
                        "status": "HIT",
                        "similarity": round(hit.similarity, 4),
                        "latency_ms": 1.0,
                        "prompt_tokens": prompt_tokens_est,
                        "cached_tokens": prompt_tokens_est,
                    }
                )
                return LookupOutcome(hit=True, doc_int_id=doc_int_id, query_vec=q_vec, lookup_hit=hit)

            return LookupOutcome(hit=False, doc_int_id=doc_int_id, query_vec=q_vec, lookup_hit=None)

    def record_miss_completion(
        self,
        namespace: str,
        doc_key: str,
        doc_version: str,
        doc_int_id: int,
        query_vec: np.ndarray,
        response_payload: dict[str, Any],
        latency_sec: float,
        prompt_tokens: int,
        cached_prompt_tokens: int | None,
        output_tokens: int = 0,
        query_text: str = "",
    ) -> None:
        """Update physics calibrator, shadow LRU, and execute admission/eviction after upstream LLM call."""
        with self._lock:
            self.semantic_misses += 1
            shadow_hit = self.shadow_prefix.access(doc_int_id)
            if cached_prompt_tokens is not None and prompt_tokens > 0:
                prefix_hit = (cached_prompt_tokens / float(prompt_tokens)) >= 0.45
            else:
                prefix_hit = shadow_hit

            if prefix_hit:
                self.observed_prefix_hits += 1
            else:
                self.observed_prefix_misses += 1
            kv_cached_eff = cached_prompt_tokens if cached_prompt_tokens is not None else (int(prompt_tokens * 0.92) if prefix_hit else 0)
            self.total_prompt_tokens += max(0, int(prompt_tokens))
            self.total_cached_kv_tokens += max(0, min(int(prompt_tokens), int(kv_cached_eff)))
            self.total_uncached_prefill_tokens += max(0, int(prompt_tokens) - int(kv_cached_eff))

            self.calibrator.observe(latency_sec=latency_sec, prompt_tokens=prompt_tokens, prefix_hit=prefix_hit, output_tokens=output_tokens)
            self.recent_events.appendleft(
                {
                    "ts": round(time.time(), 2),
                    "doc_id": doc_key,
                    "query": query_text[:110],
                    "status": "WARM_KV" if prefix_hit else "COLD_PREFILL",
                    "similarity": None,
                    "latency_ms": round(latency_sec * 1000.0, 1),
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_prompt_tokens if cached_prompt_tokens is not None else (prompt_tokens if prefix_hit else 0),
                }
            )
            if self.config.policy == "bypass" or self.config.semantic_cap == 0:
                return

            p_est, r_est = self.calibrator.estimate_pr(prompt_tokens)
            kid = self.store.match_or_create_cluster_id(doc_int_id, query_vec)
            ev = ReplayEvent(
                document_id=doc_int_id,
                key_id=kid,
                prefix_cost=p_est,
                base_cost=r_est,
                input_tokens=prompt_tokens,
                output_tokens=output_tokens,
                timestamp=time.monotonic(),
            )

            # Fast path when cache is not yet full or key already admitted
            if kid in self.policy.cache or len(self.policy.cache) < self.config.semantic_cap:
                admitted, _ = self.policy.on_miss(ev)
                if admitted:
                    self.store.put_answer(
                        kid, doc_int_id, namespace, doc_key, doc_version, query_vec, response_payload, query_preview=query_text
                    )
                self._enforce_capacity_locked()
                return

            # Off-critical-path async counterfactual replay for ShadowCachePolicy when full
            if (
                self.config.async_replay
                and isinstance(self.policy, ShadowCachePolicy)
                and self._bg_pending < 4
            ):
                self.policy.window.append(ev)
                self.policy._miss_counter += 1
                if self.policy.eval_interval > 1 and (self.policy._miss_counter % self.policy.eval_interval != 0):
                    self._enforce_capacity_locked()
                    return
                docs_c, keys_c, ps_c, rs_c = self.policy.window.snapshot_chronological()
                cache_snap = dict(self.policy.cache)
                win_counts = dict(self.policy.window.key_counts)
                key_to_doc = dict(self.policy.window.key_to_doc)
                self._bg_pending += 1
                self._executor.submit(
                    self._run_async_shadowcache_swap,
                    ev,
                    namespace,
                    doc_key,
                    doc_version,
                    query_vec,
                    response_payload,
                    query_text,
                    docs_c,
                    keys_c,
                    ps_c,
                    rs_c,
                    cache_snap,
                    win_counts,
                    key_to_doc,
                )
                return

            # Synchronous policy execution (LFU, LRU, Static, DocLFU, DirectOnly, or sync ShadowCache)
            admitted, _ = self.policy.on_miss(ev)
            if admitted:
                self.store.put_answer(
                    kid, doc_int_id, namespace, doc_key, doc_version, query_vec, response_payload, query_preview=query_text
                )
            self._enforce_capacity_locked()

    def _run_async_shadowcache_swap(
        self,
        ev: ReplayEvent,
        namespace: str,
        doc_key: str,
        doc_version: str,
        query_vec: np.ndarray,
        response_payload: dict[str, Any],
        query_text: str,
        docs_c: np.ndarray,
        keys_c: np.ndarray,
        ps_c: np.ndarray,
        rs_c: np.ndarray,
        cache_snap: dict[int, int],
        win_counts: dict[int, int],
        key_to_doc: dict[int, int],
    ) -> None:
        assert isinstance(self.policy, ShadowCachePolicy)
        t0 = time.perf_counter()
        try:
            victim, plan_pair = self.policy.evaluate_from_snapshot(
                event=ev,
                r_docs=docs_c,
                r_keys=keys_c,
                r_ps=ps_c,
                r_rs=rs_c,
                start_idx=0,
                size=int(docs_c.shape[0]),
                cache_snapshot=cache_snap,
                win_counts=win_counts,
                key_to_doc=key_to_doc,
            )
            dt = time.perf_counter() - t0
            with self._lock:
                self.policy.decisions_made += 1
                self.policy.optimizer_time_sec += dt
                if victim is not None and victim in self.policy.cache and ev.key_id not in self.policy.cache:
                    del self.policy.cache[victim]
                    self.policy.cache[ev.key_id] = ev.document_id
                    self.policy.swaps_made += 1
                    self.store.put_answer(
                        ev.key_id,
                        ev.document_id,
                        namespace,
                        doc_key,
                        doc_version,
                        query_vec,
                        response_payload,
                        query_preview=query_text,
                    )
                    if plan_pair is not None:
                        d_in, d_out = plan_pair
                        self.policy._migration_plan = (
                            d_in,
                            d_out,
                            self.policy._miss_counter + max(64, self.policy.window_size // 2),
                        )
                self._enforce_capacity_locked()
        finally:
            with self._lock:
                self._bg_pending = max(0, self._bg_pending - 1)

    def _enforce_capacity_locked(self) -> None:
        active_keys = set(self.policy.cache.keys())
        window_keys = set(self.policy.window.key_counts.keys())
        self.store.prune_inactive(active_keys, window_keys)
        assert self.store.active_answer_count() <= self.config.semantic_cap, (
            f"Zero-resurrection capacity violation: {self.store.active_answer_count()} > {self.config.semantic_cap}"
        )

    def invalidate(
        self,
        namespace: str | None = None,
        doc_id: str | None = None,
        doc_version: str | None = None,
    ) -> int:
        """Physically invalidate cached answers for a document/namespace/version."""
        with self._lock:
            removed_keys = self.store.invalidate(namespace=namespace, doc_key=doc_id, doc_version=doc_version)
            self.policy.remove_keys(removed_keys)
            self.invalidations += len(removed_keys)
            return len(removed_keys)

    def refresh_vllm_metrics(self) -> VLLMMetricsSnapshot | None:
        snap = scrape_vllm_metrics(self.config.upstream_url, timeout_sec=2.0)
        if snap is not None:
            with self._lock:
                self._last_vllm_metrics = snap
        return snap

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cal = self.calibrator.snapshot()
            evaluated = self.semantic_hits + self.semantic_misses
            hit_rate = (self.semantic_hits / evaluated) if evaluated > 0 else 0.0
            pref_total = self.observed_prefix_hits + self.observed_prefix_misses
            pref_rate = (self.observed_prefix_hits / pref_total) if pref_total > 0 else 0.0
            doc_dist = self.policy.doc_distribution()
            us_per_dec = (
                (self.policy.optimizer_time_sec * 1e6) / self.policy.decisions_made
                if self.policy.decisions_made > 0
                else 0.0
            )
            vllm_m = self._last_vllm_metrics
            return {
                "policy": self.policy.name,
                "upstream_url": self.config.upstream_url,
                "numba_jit": HAS_NUMBA,
                "vector_backend": self.store.backend_name,
                "semantic_cap": self.config.semantic_cap,
                "prefix_cap": self.config.prefix_cap,
                "active_answers": self.store.active_answer_count(),
                "active_centroids": self.store.active_centroid_count(),
                "active_docs_cached": len(doc_dist),
                "doc_concentration_hhi": round(compute_hhi(doc_dist), 4),
                "total_requests": self.total_requests,
                "bypassed_requests": self.bypassed_requests,
                "semantic_hits": self.semantic_hits,
                "semantic_misses": self.semantic_misses,
                "semantic_hit_rate": round(hit_rate, 4),
                "observed_prefix_hits": self.observed_prefix_hits,
                "observed_prefix_misses": self.observed_prefix_misses,
                "observed_prefix_hit_rate": round(pref_rate, 4),
                "decisions_made": self.policy.decisions_made,
                "swaps_made": self.policy.swaps_made,
                "optimizer_us_per_decision": round(us_per_dec, 2),
                "invalidations": self.invalidations,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_cached_kv_tokens": self.total_cached_kv_tokens,
                "total_uncached_prefill_tokens": self.total_uncached_prefill_tokens,
                "bg_replay_pending": self._bg_pending,
                "calibrator": {
                    "auto_calibrate": self.calibrator.auto_calibrate,
                    "ema_cold_sec_per_1k": cal.ema_cold_sec_per_1k,
                    "ema_base_r_sec": cal.ema_base_r_sec,
                    "n_warm_obs": cal.n_warm_obs,
                    "n_cold_obs": cal.n_cold_obs,
                    "estimated_pr_at_4k": cal.estimated_pr_at_4k,
                },
                "upstream_vllm_metrics": {
                    "prefix_cache_hits_total": vllm_m.prefix_cache_hits_total if vllm_m else None,
                    "prefix_cache_queries_total": vllm_m.prefix_cache_queries_total if vllm_m else None,
                    "cumulative_prefix_hit_rate": vllm_m.cumulative_prefix_hit_rate if vllm_m else None,
                    "kv_cache_usage_perc": vllm_m.kv_cache_usage_perc if vllm_m else None,
                },
            }

    def slots_snapshot(self) -> dict[str, Any]:
        with self._lock:
            answers = self.store.snapshot_active_answers()
            win_counts = self.policy.window.key_counts
            for item in answers:
                item["window_freq"] = int(win_counts.get(item["key_id"], 0))
            warm_kv_docs = [self.store.doc_label_for_int(d) for d in self.shadow_prefix.snapshot()]
            return {
                "policy": self.policy.name,
                "semantic_cap": self.config.semantic_cap,
                "prefix_cap": self.config.prefix_cap,
                "warm_kv_docs": warm_kv_docs,
                "slots": answers,
                "recent_events": list(self.recent_events),
                "stats": self.stats(),
            }

    def prometheus_metrics(self) -> str:
        s = self.stats()
        cal_pr = s["calibrator"]["estimated_pr_at_4k"]
        lines = [
            "# HELP shadowcache_requests_total Total HTTP requests handled by ShadowCache.",
            "# TYPE shadowcache_requests_total counter",
            f'shadowcache_requests_total{{policy="{s["policy"]}"}} {s["total_requests"]}',
            "# HELP shadowcache_semantic_hits_total Upstream semantic cache hits.",
            "# TYPE shadowcache_semantic_hits_total counter",
            f'shadowcache_semantic_hits_total{{policy="{s["policy"]}"}} {s["semantic_hits"]}',
            "# HELP shadowcache_semantic_misses_total Upstream semantic cache misses forwarded to vLLM.",
            "# TYPE shadowcache_semantic_misses_total counter",
            f'shadowcache_semantic_misses_total{{policy="{s["policy"]}"}} {s["semantic_misses"]}',
            "# HELP shadowcache_swaps_total Counterfactual cache swaps executed.",
            "# TYPE shadowcache_swaps_total counter",
            f'shadowcache_swaps_total{{policy="{s["policy"]}"}} {s["swaps_made"]}',
            "# HELP shadowcache_active_answers Current number of stored semantic answers.",
            "# TYPE shadowcache_active_answers gauge",
            f'shadowcache_active_answers{{policy="{s["policy"]}"}} {s["active_answers"]}',
            "# HELP shadowcache_doc_concentration_hhi Herfindahl-Hirschman Index of semantic cache document concentration.",
            "# TYPE shadowcache_doc_concentration_hhi gauge",
            f'shadowcache_doc_concentration_hhi{{policy="{s["policy"]}"}} {s["doc_concentration_hhi"]}',
            "# HELP shadowcache_optimizer_us_per_decision Mean counterfactual optimizer latency in microseconds.",
            "# TYPE shadowcache_optimizer_us_per_decision gauge",
            f'shadowcache_optimizer_us_per_decision{{policy="{s["policy"]}"}} {s["optimizer_us_per_decision"]}',
        ]
        if cal_pr is not None:
            lines.extend(
                [
                    "# HELP shadowcache_calibrated_pr_at_4k Online calibrated P/R ratio at 4096 prompt tokens.",
                    "# TYPE shadowcache_calibrated_pr_at_4k gauge",
                    f'shadowcache_calibrated_pr_at_4k{{policy="{s["policy"]}"}} {cal_pr:.4f}',
                ]
            )
        return "\n".join(lines) + "\n"
