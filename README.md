# ShadowCache

Drop-in OpenAI-compatible semantic caching reverse proxy with **counterfactual KV-prefix coordination** for unmodified `vLLM` / `SGLang` servers.

> Built on the theory and GPU validation in [semantic-cache-experiments](https://github.com/AmmarNadeem120/semantic-cache-experiments): instead of evicting cached semantic answers purely by hit rate (LFU/LRU), ShadowCache runs a `~66 us` Numba counterfactual shadow replay of the downstream GPU KV prefix cache (`O(W log B + kW)` sampled replay) with live damped `(P, R)` latency calibration to minimize **total GPU compute, tail latency, and electricity** without modifying `vLLM`.

## Features

- **OpenAI-Compatible Reverse Proxy:** Supports `POST /v1/chat/completions` (both JSON and `stream: true` SSE), `POST /v1/completions`, and `GET /v1/models`.
- **Automatic & Explicit Prefix Scoping:** Automatically hashes shared system/document context prefixes into `doc_id`s from standard OpenAI `messages`, or honors explicit `X-ShadowCache-Doc-ID`, `X-ShadowCache-Query`, `X-ShadowCache-Namespace`, and `X-ShadowCache-Doc-Version` headers.
- **Zero-Resurrection Capacity Enforcement:** Evicted answers are physically deleted from the vector store (FAISS `IndexFlatIP` when installed, exact NumPy fallback), guaranteeing strict `<= B` storage bounds.
- **Off-Critical-Path Async Replay:** Counterfactual eviction runs in a background worker thread while serving lookups at sub-millisecond latency.
- **Damped Online `(P, R)` Physics Calibrator:** Continuously measures warm vs. cold latency from live upstream responses; automatically stops sacrificing semantic hits when short prompts or long reasoning push `P/R < 1`.
- **Operational Plumbing:** Document-version / namespace invalidation (`POST /admin/invalidate`), live policy reset without reloading 100B+ weights (`POST /admin/reset`), Prometheus `/metrics`, and multi-GPU NVML power integration (`1x-8x` GPUs).

## Quick Start

```bash
pip install -e ".[all]"

# Point ShadowCache at any unmodified vLLM server
shadowcache serve \
  --upstream http://127.0.0.1:8000 \
  --port 8080 \
  --policy shadowcache \
  --semantic-cap 256 \
  --prefix-cap 8 \
  --sample-k 16 \
  --eval-interval 5
```

### Local Self-Contained Benchmark (Mock vLLM, No GPU Required)

```bash
python -m benchmarks.bench_proxy --mock-upstream --mock-embedder --n-requests 240 --warmup 60
```

## Flagship Mistral Open-Weight Cluster Recipes (`scripts/slurm/`)

Run the zero-GPU preflight check on the cluster first:

```bash
bash scripts/slurm/preflight_cluster.sh
```

Then submit the target scaling tier (designed for Duke `compsci-gpu` 96 GB RTX PRO 6000 Blackwell nodes):

1. **`Mistral-Small-4-119B-2603-NVFP4` (1x Blackwell, 96 GB, Apache 2.0 MoE):**
   `sbatch scripts/slurm/run_mistral_small4_119b.sbatch`
2. **`Devstral-2-123B-Instruct-2512` (2x Blackwell, 192 GB, single-node TP=2 FP8 dense):**
   `sbatch scripts/slurm/run_devstral2_123b.sbatch`
3. **`Mistral-Large-3-675B-Instruct-2512-NVFP4` (2x4 Blackwell, 768 GB, Ray TP=4 PP=2, Apache 2.0 MoE):**
   `sbatch scripts/slurm/run_mistral_large3_675b_2node.sbatch`

## Testing

```bash
pytest -v tests
```
