#!/usr/bin/env bash
#SBATCH --job-name=sc_devstral2_123b
#SBATCH --partition=compsci-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sc_devstral2_123b_%j.out
#SBATCH --error=logs/sc_devstral2_123b_%j.err

set -euo pipefail
mkdir -p logs results "/usr/project/xtmp/$USER/hf_cache"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER-${SLURM_JOB_ID:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="mistralai/Devstral-2-123B-Instruct-2512"
VLLM_PORT=8000
PROXY_PORT=8080

echo "=== Launching stock vLLM for $MODEL on 2x Blackwell (192GB, TP=2) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 2 \
  --enable-prefix-caching \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  > "logs/vllm_devstral2_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

echo "Waiting for vLLM /health on port $VLLM_PORT..."
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM ready after ${i} checks."
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. Check logs/vllm_devstral2_${SLURM_JOB_ID}.log" >&2
    exit 1
  fi
  sleep 5
done

echo "=== Running ShadowCache Proxy Benchmark Sweep ==="
python3 -u -m benchmarks.bench_proxy \
  --upstream "http://127.0.0.1:${VLLM_PORT}" \
  --proxy-port "$PROXY_PORT" \
  --model "$MODEL" \
  --policies bypass lfu doc_lfu direct_only shadowcache \
  --workload predictable_sequences \
  --n-docs 8 --q-per-doc 4 --doc-chars 40000 \
  --semantic-cap 16 --prefix-cap 4 --window-size 256 \
  --n-requests 400 --warmup 100 --concurrency 4 --max-tokens 48 \
  --output-dir "results/devstral2_123b"
