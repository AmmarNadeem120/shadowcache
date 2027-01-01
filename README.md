# ShadowCache

Drop-in OpenAI-compatible semantic caching reverse proxy and live Web Console with **counterfactual KV-prefix coordination** for unmodified `vLLM`, `SGLang`, `Ollama`, or Mistral endpoints.

> Built on the theory and GPU validation in [semantic-cache-experiments](https://github.com/AmmarNadeem120/semantic-cache-experiments): instead of evicting cached semantic answers purely by hit rate (LFU/LRU), ShadowCache runs a `~66 us` Numba counterfactual shadow replay of the downstream GPU KV prefix cache (`O(W log B + kW)` sampled replay) with live damped `(P, R)` latency calibration to minimize **total GPU prefill compute, tail latency, and electricity** without modifying `vLLM` or model weights.

## Experience It in 30 Seconds (Live Web Console `/ui`)

### 1. Local Interactive Demo (No GPU Required)
```bash
pip install -e ".[jit]"
shadowcache demo --mock-upstream --mock-embedder
# Open http://127.0.0.1:8080/ui
```
Or with Docker:
```bash
docker compose --profile demo up --build
```

In **`http://127.0.0.1:8080/ui`**, you can:
- Chat normally with streaming SSE over 8 shared long documents (or click **`+ Custom Document`** to paste your own).
- Watch each reply tag **`HIT`** (semantic cache hit), **`WARM_KV`** (GPU KV prefix hit), or **`COLD_PREFILL`** (full prefill).
- Click **`Compare All 3`** to replay the exact same 120-request multi-user stream across **`Bypass`** (stock prefix caching only), **`LFU`** (standard semantic caching), and **`ShadowCache`**, displaying live wall-clock time, P95 latency, downstream KV hit rate, uncached prefill tokens, and document concentration (`HHI`).

### 2. In Front of Any Live `vLLM` / Mistral Server
```bash
# Point at a local or cluster vLLM server serving any Mistral checkpoint
shadowcache serve \
  --upstream http://127.0.0.1:8000 \
  --port 8080 \
  --policy shadowcache \
  --semantic-cap 256 \
  --prefix-cap 8 \
  --sample-k 16 \
  --eval-interval 5

# Or point directly at Mistral La Plateforme API
MISTRAL_API_KEY=... docker compose --profile mistral-api up --build
```

Any OpenAI SDK client works unmodified by setting `base_url="http://127.0.0.1:8080/v1"`, and the live telemetry console is always available at `http://127.0.0.1:8080/ui`.

## Core Capabilities

- **OpenAI-Compatible Reverse Proxy:** `POST /v1/chat/completions` (JSON + SSE `stream: true` with cached SSE replay), `POST /v1/completions`, and `GET /v1/models`.
- **Automatic & Explicit Prefix Scoping:** Automatically hashes shared system/document prefixes from standard OpenAI `messages`, or honors explicit `X-ShadowCache-Doc-ID`, `X-ShadowCache-Query`, `X-ShadowCache-Namespace`, and `X-ShadowCache-Doc-Version` headers.
- **Zero-Resurrection Capacity Enforcement:** Evicted answers are physically deleted from the vector store (FAISS `IndexFlatIP` when installed, exact NumPy fallback), enforcing strict `<= B` storage bounds.
- **Damped Online `(P, R)` Physics Calibrator:** Continuously measures warm vs. cold latency from live upstream responses; automatically stops sacrificing semantic hits when short prompts or long reasoning push `P/R < 1`.
- **Operational Plumbing:** Document-version / namespace invalidation (`POST /admin/invalidate`), live policy switching without reloading 100B+ weights (`POST /admin/reset`), Prometheus `/metrics`, live slot/KV inspector (`GET /shadowcache/slots`), and 20 Hz multi-GPU NVML power integration.

## Flagship Mistral Open-Weight Cluster Benchmarks (`scripts/slurm/`)

Aligned protocol across all scaling tiers (`deepmind/narrativeqa` `12.5k`-token shared docs, `D=8`, `C_p=4` via `--num-gpu-blocks-override`, `B=16`, `C=4`, `3` seeds, `5` policies, CPU-pinned `all-MiniLM-L6-v2` at `tau=0.90`, live NVML Joules):

- **`Mistral-Small-4-119B-2603-NVFP4`** (`1x` 96 GB Blackwell, Apache 2.0 sparse MoE): `scripts/slurm/run_mistral_small4_119b.sbatch`
- **`Devstral-2-123B-Instruct-2512`** (`4x` RTX 6000 Ada / `2x` Blackwell, FP8 dense): `scripts/slurm/run_dcc_devstral2_123b_ada.sbatch`
- **`Mistral-Large-3-675B-Instruct-2512-NVFP4`** (`8x` Blackwell Ray `TP=4, PP=2`, Apache 2.0 MoE): `scripts/slurm/run_mistral_large3_675b_2node.sbatch`
- **`Mistral-Large-4-1T-A52B-NVFP4`** (`8x` Blackwell Ray `TP=4, PP=2`, 1T MoE): `scripts/slurm/run_mistral_large4_1t_2node.sbatch`
- **Live Interactive `Mistral-Small-4-119B` Console on 1x Blackwell:** `scripts/slurm/serve_interactive_mistral.sbatch`

## Testing

```bash
pytest -v tests
```
