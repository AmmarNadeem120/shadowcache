#!/usr/bin/env bash
#SBATCH --job-name=sc_devstral2_123b
#SBATCH --partition=compsci-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=88G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sc_devstral2_123b_%j.out
#SBATCH --error=logs/sc_devstral2_123b_%j.err

set -euo pipefail
OUT_DIR="results/devstral2_123b"
mkdir -p logs "$OUT_DIR" "/usr/project/xtmp/$USER/hf_cache"

VLLM_LOG="logs/vllm_devstral2_${SLURM_JOB_ID:-local}.log"
BENCH_LOG="$OUT_DIR/bench_stdout_${SLURM_JOB_ID:-local}.log"
VLLM_PID=""

cleanup_and_push() {
  local rc=$?
  if [ -n "$VLLM_PID" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
  fi
  if [ -f "$VLLM_LOG" ]; then
    tail -n 300 "$VLLM_LOG" > "$OUT_DIR/vllm_tail_${SLURM_JOB_ID:-local}.log" || true
  fi
  echo "exit_code=${rc} job_id=${SLURM_JOB_ID:-local} host=$(hostname) finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$OUT_DIR/run_status_${SLURM_JOB_ID:-local}.txt"
  bash scripts/slurm/git_sync_results.sh \
    "Results: Devstral-2-123B (job ${SLURM_JOB_ID:-local}, rc=${rc})" "$OUT_DIR" || true
  exit "$rc"
}
trap cleanup_and_push EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv | tee "$OUT_DIR/gpu_info_${SLURM_JOB_ID:-local}.csv"
module load cuda/cuda-13.0 2>/dev/null || module load cuda/13.0 2>/dev/null || module load cuda/cuda-12.9 2>/dev/null || true
export NVCC_APPEND_FLAGS="-allow-unsupported-compiler"
if [ -x /usr/bin/gcc-14 ] && [ -x /usr/bin/g++-14 ]; then export CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14; fi
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export FLASHINFER_WORKSPACE_BASE="/usr/project/xtmp/$USER/flashinfer_cache"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL="mistralai/Devstral-2-123B-Instruct-2512"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18000 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))

echo "=== Launching stock vLLM for $MODEL on 2x Blackwell (192GB, TP=2) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 2 \
  --enable-prefix-caching \
  --num-gpu-blocks-override "$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 16 --concurrency 4)" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --kernel-config '{"enable_flashinfer_autotune": false}' \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM /health on port $VLLM_PORT..."
READY=0
for i in $(seq 1 900); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM ready after ${i} checks."
    READY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. See $VLLM_LOG" >&2
    exit 1
  fi
  sleep 5
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: Timed out waiting for vLLM /health" >&2
  exit 1
fi

echo "=== Running ShadowCache Proxy Benchmark Sweep ==="
python3 -u -m benchmarks.bench_proxy \
  --upstream "http://127.0.0.1:${VLLM_PORT}" \
  --proxy-port "$PROXY_PORT" \
  --model "$MODEL" \
  --policies bypass lfu doc_lfu direct_only shadowcache \
  --workload predictable_sequences \
  --dataset narrativeqa --n-docs 8 --q-per-doc 4 --doc-chars 48000 --seeds ${SHADOWCACHE_SEEDS:-42 43 44 45 46 47 48 49 50 51} \
  --semantic-cap 16 --prefix-cap 4 --window-size 256 \
  --n-requests 400 --warmup 100 --concurrency 4 --max-tokens 48 \
  --output-dir "$OUT_DIR" 2>&1 | tee "$BENCH_LOG"
