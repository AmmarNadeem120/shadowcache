#!/usr/bin/env bash
#SBATCH --job-name=sc_dcc_dev2_ada4
#SBATCH --account=coursesf26ece685
#SBATCH --partition=scavenger-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:6000_ada:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/sc_dcc_dev2_ada4_%j.out
#SBATCH --error=logs/sc_dcc_dev2_ada4_%j.err

# Devstral-2-123B-Instruct-2512 (FP8, ~144 GB) on single-node 4x RTX 6000 Ada (192 GB, native FP8, TP=4)
# Strictly aligned NarrativeQA 12.5k + C_p=4 (--num-gpu-blocks-override) + 3 seeds.
set -euo pipefail
OUT_DIR="results/dcc_ada4_devstral2_123b_fp8"
WORK_ROOT="/work/$USER"
mkdir -p logs "$OUT_DIR" "$WORK_ROOT/hf_cache"

VLLM_LOG="logs/vllm_dcc_dev2_ada4_${SLURM_JOB_ID:-local}.log"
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
    "DCC 4x 6000 Ada: Devstral-2-123B FP8 (job ${SLURM_JOB_ID:-local}, rc=${rc})" "$OUT_DIR" || true
  exit "$rc"
}
trap cleanup_and_push EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv | tee "$OUT_DIR/gpu_info_${SLURM_JOB_ID:-local}.csv"
module load cuda/13.3 2>/dev/null || module load cuda/12.8 2>/dev/null || true
source "$WORK_ROOT/.venvs/shadowcache/bin/activate"

export HF_HOME="$WORK_ROOT/hf_cache"
export TOKENIZERS_PARALLELISM=false
export FLASHINFER_WORKSPACE_BASE="$WORK_ROOT/flashinfer_cache"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL="mistralai/Devstral-2-123B-Instruct-2512"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18000 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))

KV_BLOCKS=$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 16 --concurrency 4)
echo "=== Launching stock vLLM for $MODEL (FP8) on 4x RTX 6000 Ada (192 GB, TP=4), kv_blocks=$KV_BLOCKS ==="

vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 4 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --num-gpu-blocks-override "$KV_BLOCKS" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --kernel-config '{"enable_flashinfer_autotune": false}' \
  --max-model-len 20480 \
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

echo "=== Running ShadowCache Proxy Benchmark Sweep on 4x RTX 6000 Ada (123B FP8) ==="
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
