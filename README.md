# ShadowCache

Production OpenAI-compatible semantic caching proxy and zero-dependency **Rust counterfactual KV-coordination core** (`rust/shadowcache-core`) for unmodified `vLLM` / `SGLang` / `NVIDIA Dynamo` deployments.

> Companion systems repository to [semantic-cache-experiments](https://github.com/AmmarNadeem120/semantic-cache-experiments): instead of evicting cached semantic answers purely by hit rate (LFU/LRU), ShadowCache runs an `O(W log B + kW)` counterfactual shadow replay of the downstream GPU KV prefix cache with damped online `(P, R)` latency calibration to minimize **total GPU prefill compute, tail latency, and electricity** with zero changes to `vLLM` or model weights.

## Components

1. **`rust/shadowcache-core/`** — Pure safe Rust (`#![forbid(unsafe_code)]`, zero external dependencies) implementation of the zero-copy ring buffer, exhaustive & `O(W log B + kW)` splinter-aware sampled counterfactual replay kernels, `DampedPhysicsCalibrator`, `ShadowCachePolicy`, and `KvBlockEvent::Store / Remove` ingestion for multi-replica KV routers (e.g. NVIDIA Dynamo `KvIndexer`).
   - Verified release latency (`cargo run --release --example bench_kernel`): **`19.6 us/decision`** at `B=16, W=256`; **`107.0 us/decision`** at `B=256, W=512, k=16`; **`473.1 us/decision`** at `B=1024, W=512, k=16`.
2. **`shadowcache/`** — Drop-in OpenAI-compatible FastAPI reverse proxy (`POST /v1/chat/completions` JSON + SSE streaming, `POST /v1/completions`, `GET /v1/models`, `POST /admin/invalidate`, `POST /admin/reset`, `GET /shadowcache/stats`, `GET /metrics`) with FAISS/NumPy zero-resurrection storage and off-critical-path async replay.
3. **`benchmarks/` & `scripts/slurm/`** — Aligned 3-seed `NarrativeQA 12.5k` multi-GPU benchmark suite (`D=8, C_p=4, B=16, C=4`, real `all-MiniLM-L6-v2`, stock `vLLM` `/metrics`, 20 Hz multi-GPU NVML Joules) targeting:
   - `mistralai/Mistral-Small-4-119B-2603-NVFP4` (1x 96 GB Blackwell)
   - `mistralai/Devstral-2-123B-Instruct-2512` (4x RTX 6000 Ada FP8)
   - `mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4` (8x Blackwell Ray `TP=4, PP=2`)
   - `mistralai/Mistral-Large-4-1T-A52B-NVFP4` (8x Blackwell Ray `TP=4, PP=2`)

## Quick Start

```bash
pip install -e ".[all]"

# Run in front of any unmodified vLLM server
shadowcache serve \
  --upstream http://127.0.0.1:8000 \
  --port 8080 \
  --policy shadowcache \
  --semantic-cap 256 \
  --prefix-cap 8 \
  --sample-k 16 \
  --eval-interval 5
```

Or via Docker:
```bash
UPSTREAM_URL=http://host.docker.internal:8000 docker compose up --build
```

## Testing

```bash
# Python proxy & Numba kernel suite
pytest -v tests

# Rust core tests, lints, and microbenchmark
cd rust/shadowcache-core
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo run --release --example bench_kernel
```
