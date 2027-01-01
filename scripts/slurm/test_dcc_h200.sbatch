#!/usr/bin/env bash
#SBATCH --job-name=sc_dcc_h200_test
#SBATCH --account=coursesf26ece685
#SBATCH --partition=scavenger
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sc_dcc_h200_test_%j.out
#SBATCH --error=logs/sc_dcc_h200_test_%j.err

# Fast DCC 1x H200 (141 GB HBM3e) end-to-end test:
# Runs stock vLLM serving mistralai/Mistral-Small-4-119B-2603 (FP8, ~111 GB)
# behind ShadowCache Proxy with controlled KV pressure (D=8 docs, C_p=4) and
# auto-commits + pushes all logs & CSV/JSON results to origin/main.
set -euo pipefail
OUT_DIR="results/dcc_h200_ms4_119b_fp8"
WORK_ROOT="/work/$USER"
mkdir -p logs "$OUT_DIR" "$WORK_ROOT/hf_cache"

VLLM_LOG="logs/vllm_dcc_h200_${SLURM_JOB_ID:-local}.log"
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
    "DCC 1x H200 test: Mistral-Small-4-119B FP8 (job ${SLURM_JOB_ID:-local}, rc=${rc})" "$OUT_DIR" || true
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

MODEL="mistralai/Mistral-Small-4-119B-2603"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18000 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))

# Enforce genuine D=8 > C_p=4 KV capacity pressure (~10k tokens/doc -> ~819 MLA 64-token blocks)
KV_BLOCKS=$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 64 --concurrency 4)
echo "=== Launching stock vLLM for $MODEL (FP8) on 1x H200 (141 GB), kv_blocks=$KV_BLOCKS ==="

vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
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
for i in $(seq 1 720); do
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

echo "=== Running ShadowCache Proxy Benchmark Sweep on 1x H200 ==="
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
