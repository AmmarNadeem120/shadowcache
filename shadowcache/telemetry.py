"""Live hardware telemetry: damped (P, R) physics calibrator, vLLM /metrics scraper, and multi-GPU NVML monitor."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
import urllib.request


@dataclass(slots=True)
class CalibratorSnapshot:
    ema_cold_sec_per_1k: float | None
    ema_base_r_sec: float | None
    n_warm_obs: int
    n_cold_obs: int
    estimated_pr_at_4k: float | None


class DampedPhysicsCalibrator:
    """Concurrency-safe online (P, R) hardware calibrator with neutral 1:1 cold-start prior.

    Under concurrent continuous batching (C > 1) with chunked prefill, raw mean warm-hit
    latency gets polluted by head-of-line blocking behind concurrent cold prefills.
    To isolate true uncontended decode cost R while staying accurate under heterogeneous
    output lengths (e.g. short QA vs. long reasoning), we maintain a rolling window of
    recent observations and compute:
      - Uncontended decode rate: p20(warm_latency / output_tokens) * p50(output_tokens)
        (or p20(warm_latency) when output_tokens is unavailable)
      - Cold prefill cost per 1k tokens: p50(max(1e-4, cold_latency - R_req) / (prompt_tokens/1024))
    Falls back cleanly to identical estimates when C=1 and still detects P/R < 1 on short
    prompts or long chain-of-thought outputs.
    """

    def __init__(
        self,
        auto_calibrate: bool = True,
        default_p_per_1k: float = 1.0,
        default_r: float = 1.0,
        ema_min_alpha: float = 0.05,
        window_len: int = 64,
    ) -> None:
        self.auto_calibrate = auto_calibrate
        self.default_p_per_1k = max(1e-4, float(default_p_per_1k))
        self.default_r = max(1e-4, float(default_r))
        self.ema_min_alpha = max(0.005, min(0.5, float(ema_min_alpha)))
        self.window_len = max(8, int(window_len))

        self.ema_cold_sec_per_1k: float | None = None
        self.ema_base_r_sec: float | None = None
        self.n_warm_obs: int = 0
        self.n_cold_obs: int = 0
        self._warm_sec_per_tok: list[float] = []
        self._warm_out_toks: list[int] = []
        self._warm_raw_lat: list[float] = []
        self._cold_samples: list[tuple[float, float, int]] = []  # (latency_sec, tok_k, out_toks)
        self._sec_per_out_tok: float | None = None

    @staticmethod
    def _quantile(vals: list[float], q: float) -> float:
        s = sorted(vals)
        idx = int(round(q * (len(s) - 1)))
        idx = max(0, min(len(s) - 1, idx))
        return float(s[idx])

    def reset(self) -> None:
        self.ema_cold_sec_per_1k = None
        self.ema_base_r_sec = None
        self.n_warm_obs = 0
        self.n_cold_obs = 0
        self._warm_sec_per_tok.clear()
        self._warm_out_toks.clear()
        self._warm_raw_lat.clear()
        self._cold_samples.clear()
        self._sec_per_out_tok = None

    def _recompute_estimates(self) -> None:
        if self._warm_sec_per_tok and self._warm_out_toks:
            rate = self._quantile(self._warm_sec_per_tok, 0.20)
            med_out = self._quantile([float(x) for x in self._warm_out_toks], 0.50)
            self._sec_per_out_tok = max(1e-6, rate)
            self.ema_base_r_sec = max(1e-4, self._sec_per_out_tok * max(1.0, med_out))
        elif self._warm_raw_lat:
            self._sec_per_out_tok = None
            self.ema_base_r_sec = max(1e-4, self._quantile(self._warm_raw_lat, 0.20))

        if self._cold_samples and self.ema_base_r_sec is not None:
            p_per_1k_vals: list[float] = []
            for lat, tok_k, out_toks in self._cold_samples:
                if self._sec_per_out_tok is not None and out_toks > 0:
                    r_req = self._sec_per_out_tok * float(out_toks)
                else:
                    r_req = self.ema_base_r_sec
                obs_p = max(1e-4, lat - r_req) / tok_k
                p_per_1k_vals.append(obs_p)
            self.ema_cold_sec_per_1k = max(1e-4, self._quantile(p_per_1k_vals, 0.50))

    def estimate_pr(self, prompt_tokens: int) -> tuple[float, float]:
        """Return (P_est, R_est) for a request of prompt_tokens length."""
        tok_k = max(0.25, float(prompt_tokens) / 1024.0)
        if not self.auto_calibrate:
            return max(1e-4, tok_k * self.default_p_per_1k), self.default_r
        if self.ema_base_r_sec is not None and self.ema_cold_sec_per_1k is not None:
            p_est = max(1e-4, tok_k * self.ema_cold_sec_per_1k)
            r_est = max(1e-4, self.ema_base_r_sec)
            return p_est, r_est
        return 1.0, 1.0

    def observe(
        self,
        latency_sec: float,
        prompt_tokens: int,
        prefix_hit: bool,
        prefill_sec: float | None = None,
        decode_sec: float | None = None,
        output_tokens: int = 0,
    ) -> None:
        """Update concurrency-safe online (P, R) estimates from a completed upstream LLM call."""
        if not self.auto_calibrate or latency_sec <= 0.0:
            return
        tok_k = max(0.25, float(max(1, prompt_tokens)) / 1024.0)
        out_t = max(0, int(output_tokens))
        if prefix_hit:
            self.n_warm_obs += 1
            self._warm_raw_lat.append(max(1e-4, float(latency_sec)))
            if len(self._warm_raw_lat) > self.window_len:
                self._warm_raw_lat.pop(0)
            if out_t > 0:
                self._warm_sec_per_tok.append(max(1e-6, float(latency_sec) / float(out_t)))
                self._warm_out_toks.append(out_t)
                if len(self._warm_sec_per_tok) > self.window_len:
                    self._warm_sec_per_tok.pop(0)
                    self._warm_out_toks.pop(0)
            self._recompute_estimates()
        else:
            self.n_cold_obs += 1
            self._cold_samples.append((float(latency_sec), tok_k, out_t))
            if len(self._cold_samples) > self.window_len:
                self._cold_samples.pop(0)
            if self.ema_base_r_sec is not None:
                self._recompute_estimates()
            elif prefill_sec is not None and decode_sec is not None and prefill_sec > 0.0 and decode_sec > 0.0:
                self.n_warm_obs = max(1, self.n_warm_obs)
                self.ema_base_r_sec = max(1e-4, float(decode_sec))
                self.ema_cold_sec_per_1k = max(1e-4, float(prefill_sec) / tok_k)

    def snapshot(self, ref_tokens: int = 4096) -> CalibratorSnapshot:
        pr = None
        if self.ema_base_r_sec is not None and self.ema_cold_sec_per_1k is not None:
            pr = (self.ema_cold_sec_per_1k * (ref_tokens / 1024.0)) / max(1e-4, self.ema_base_r_sec)
        return CalibratorSnapshot(
            ema_cold_sec_per_1k=self.ema_cold_sec_per_1k,
            ema_base_r_sec=self.ema_base_r_sec,
            n_warm_obs=self.n_warm_obs,
            n_cold_obs=self.n_cold_obs,
            estimated_pr_at_4k=pr,
        )

@dataclass(slots=True)
class VLLMMetricsSnapshot:
    prefix_cache_hits_total: float | None = None
    prefix_cache_queries_total: float | None = None
    kv_cache_usage_perc: float | None = None
    num_requests_running: float | None = None
    num_requests_waiting: float | None = None
    scraped_at: float = 0.0

    @property
    def cumulative_prefix_hit_rate(self) -> float | None:
        if (
            self.prefix_cache_hits_total is None
            or self.prefix_cache_queries_total is None
            or self.prefix_cache_queries_total <= 0.0
        ):
            return None
        return self.prefix_cache_hits_total / self.prefix_cache_queries_total


def parse_vllm_prometheus(text: str) -> VLLMMetricsSnapshot:
    """Parse stock vLLM Prometheus /metrics exposition text."""
    hits: float | None = None
    queries: float | None = None
    kv_usage: float | None = None
    running: float | None = None
    waiting: float | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].split("{", 1)[0]
        try:
            val = float(parts[-1])
        except ValueError:
            continue

        if "prefix_cache_hits_total" in metric_name:
            hits = (hits or 0.0) + val
        elif "prefix_cache_queries_total" in metric_name:
            queries = (queries or 0.0) + val
        elif "kv_cache_usage_perc" in metric_name or "gpu_cache_usage_perc" in metric_name:
            kv_usage = val if kv_usage is None else max(kv_usage, val)
        elif "num_requests_running" in metric_name:
            running = (running or 0.0) + val
        elif "num_requests_waiting" in metric_name:
            waiting = (waiting or 0.0) + val

    return VLLMMetricsSnapshot(
        prefix_cache_hits_total=hits,
        prefix_cache_queries_total=queries,
        kv_cache_usage_perc=kv_usage,
        num_requests_running=running,
        num_requests_waiting=waiting,
        scraped_at=time.monotonic(),
    )


def scrape_vllm_metrics(base_url: str, timeout_sec: float = 3.0) -> VLLMMetricsSnapshot | None:
    """Fetch and parse upstream vLLM /metrics without failing on unavailable servers."""
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return parse_vllm_prometheus(text)
    except Exception:
        return None


class MultiGPUEnergyMonitor:
    """Live 20 Hz NVML monitor aggregating total Joules across 1x-8x visible GPUs."""

    def __init__(self, poll_interval_sec: float = 0.05) -> None:
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.available = False
        self.gpu_count = 0
        self.energy_joules = 0.0
        self.peak_memory_mb_total = 0.0
        self.peak_power_watts_total = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handles: list[object] = []
        self._pynvml = None

    def start(self) -> None:
        self.energy_joules = 0.0
        self.peak_memory_mb_total = 0.0
        self.peak_power_watts_total = 0.0
        self._handles = []
        self._stop.clear()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if cvd:
                for tok in (t.strip() for t in cvd.split(",") if t.strip()):
                    if tok.isdigit():
                        self._handles.append(pynvml.nvmlDeviceGetHandleByIndex(int(tok)))
                    else:
                        try:
                            self._handles.append(pynvml.nvmlDeviceGetHandleByUUID(tok))
                        except Exception:
                            self._handles.append(pynvml.nvmlDeviceGetHandleByUUID(tok.encode("utf-8")))
            else:
                count = int(pynvml.nvmlDeviceGetCount())
                for i in range(count):
                    self._handles.append(pynvml.nvmlDeviceGetHandleByIndex(i))

            self.gpu_count = len(self._handles)
            self.available = self.gpu_count > 0
            if self.available:
                self._thread = threading.Thread(target=self._poll_loop, daemon=True)
                self._thread.start()
        except Exception:
            self.available = False
            self.gpu_count = 0

    def _poll_loop(self) -> None:
        assert self._pynvml is not None
        prev_t = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.poll_interval_sec)
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            total_watts = 0.0
            total_mem_mb = 0.0
            for handle in self._handles:
                try:
                    total_watts += self._pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                    total_mem_mb += mem.used / (1024.0 * 1024.0)
                except Exception:
                    pass
            self.energy_joules += total_watts * dt
            self.peak_power_watts_total = max(self.peak_power_watts_total, total_watts)
            self.peak_memory_mb_total = max(self.peak_memory_mb_total, total_mem_mb)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
        return {
            "gpu_count": float(self.gpu_count),
            "gpu_energy_joules": float(self.energy_joules),
            "gpu_peak_power_watts": float(self.peak_power_watts_total),
            "gpu_peak_memory_mb": float(self.peak_memory_mb_total),
            "nvml_available": 1.0 if self.available else 0.0,
        }
