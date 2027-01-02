#!/usr/bin/env bash
#SBATCH --job-name=sc_modal_dflash
#SBATCH --partition=compsci-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sc_modal_dflash_%j.out
#SBATCH --error=logs/sc_modal_dflash_%j.err

# Self-contained 2x2 Modal Labs DFlash + ShadowCache benchmark (isolated in extras/modal_dflash/).
# Arm 1: Autoregressive Qwen/Qwen3.5-27B (no DFlash) x {bypass, lfu, doc_lfu, direct_only, shadowcache}
# Arm 2: DFlash Qwen/Qwen3.5-27B + modal-labs/Qwen3.5-27B-DFlash x {bypass, lfu, doc_lfu, direct_only, shadowcache}
# Auto-commits and pushes extras/modal_dflash/results/ to origin/main on exit.
set -euo pipefail

ROOT_OUT="extras/modal_dflash/results"
AR_OUT="${ROOT_OUT}/ar_baseline"
DF_OUT="${ROOT_OUT}/dflash"
mkdir -p logs "$AR_OUT" "$DF_OUT" "/usr/project/xtmp/$USER/hf_cache"

JOB_ID="${SLURM_JOB_ID:-local}"
VLLM_PID=""
AR_VLLM_LOG="logs/vllm_modal_ar_${JOB_ID}.log"
DF_VLLM_LOG="logs/vllm_modal_df_${JOB_ID}.log"

stop_vllm() {
  if [ -n "$VLLM_PID" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
  fi
}

cleanup_and_push() {
  local rc=$?
  stop_vllm
  if [ -f "$AR_VLLM_LOG" ]; then tail -n 250 "$AR_VLLM_LOG" > "${AR_OUT}/vllm_tail_${JOB_ID}.log" || true; fi
  if [ -f "$DF_VLLM_LOG" ]; then tail -n 250 "$DF_VLLM_LOG" > "${DF_OUT}/vllm_tail_${JOB_ID}.log" || true; fi
  echo "exit_code=${rc} job_id=${JOB_ID} host=$(hostname) finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${ROOT_OUT}/run_status_${JOB_ID}.txt"
  bash scripts/slurm/git_sync_results.sh "Results: Modal DFlash 27B 2x2 benchmark (job ${JOB_ID}, rc=${rc})" "$ROOT_OUT" || true
  exit "$rc"
}
trap cleanup_and_push EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv | tee "${ROOT_OUT}/gpu_info_${JOB_ID}.csv"
module load cuda/cuda-13.0 2>/dev/null || module load cuda/13.0 2>/dev/null || module load cuda/cuda-12.9 2>/dev/null || true
export NVCC_APPEND_FLAGS="-allow-unsupported-compiler"
if [ -x /usr/bin/gcc-14 ] && [ -x /usr/bin/g++-14 ]; then export CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14; fi
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export FLASHINFER_WORKSPACE_BASE="/usr/project/xtmp/$USER/flashinfer_cache"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL="Qwen/Qwen3.5-27B"
DRAFTER="modal-labs/Qwen3.5-27B-DFlash"
SEEDS="${MODAL_DFLASH_SEEDS:-42 43 44 45 46}"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18200 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))
KV_BLOCKS="$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 64 --concurrency 4)"
echo "=== Modal DFlash 2x2 Setup: model=${MODEL}, drafter=${DRAFTER}, kv_blocks=${KV_BLOCKS}, seeds=${SEEDS} ==="

wait_health() {
  local label="$1"
  local vlog="$2"
  for i in $(seq 1 720); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
      echo "[${label}] vLLM ready after ${i} checks."
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "ERROR: [${label}] vLLM exited prematurely. See ${vlog}" >&2
      return 1
    fi
    sleep 5
  done
  echo "ERROR: [${label}] Timed out waiting for /health" >&2
  return 1
}

run_arm() {
  local label="$1"
  local out_dir="$2"
  python3 -u -m benchmarks.bench_proxy \
    --upstream "http://127.0.0.1:${VLLM_PORT}" \
    --proxy-port "$PROXY_PORT" \
    --model "$MODEL" \
    --policies bypass lfu doc_lfu direct_only shadowcache \
    --workload predictable_sequences \
    --dataset narrativeqa --n-docs 8 --q-per-doc 4 --doc-chars 48000 --seeds $SEEDS \
    --semantic-cap 16 --prefix-cap 4 --window-size 256 \
    --n-requests 400 --warmup 100 --concurrency 4 --max-tokens 128 \
    --output-dir "$out_dir" 2>&1 | tee "${out_dir}/bench_stdout_${JOB_ID}.log"
}

# --- ARM 1: Autoregressive Baseline (no DFlash) ---
echo "=== [ARM 1/2] Launching Autoregressive vLLM (${MODEL}, no DFlash) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --block-size 64 \
  --num-gpu-blocks-override "$KV_BLOCKS" \
  --kernel-config '{"enable_flashinfer_autotune": false}' \
  --max-model-len 24576 \
  --gpu-memory-utilization 0.90 \
  > "$AR_VLLM_LOG" 2>&1 &
VLLM_PID=$!
wait_health "AR" "$AR_VLLM_LOG"
run_arm "AR" "$AR_OUT"
curl -sf "http://127.0.0.1:${VLLM_PORT}/metrics" | grep -E "vllm:(prefix_cache|spec_decode|e2e_request|time_to_first|time_per_output)" > "${AR_OUT}/vllm_metrics_${JOB_ID}.txt" || true
stop_vllm
sleep 5

# --- ARM 2: Modal Labs DFlash Speculative Decoding ---
echo "=== [ARM 2/2] Launching DFlash vLLM (${MODEL} + ${DRAFTER}) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --block-size 64 \
  --num-gpu-blocks-override "$KV_BLOCKS" \
  --speculative-config "{"method": "dflash", "model": "${DRAFTER}", "num_speculative_tokens": 15}" \
  --kernel-config '{"enable_flashinfer_autotune": false}' \
  --max-model-len 24576 \
  --gpu-memory-utilization 0.92 \
  > "$DF_VLLM_LOG" 2>&1 &
VLLM_PID=$!
wait_health "DFLASH" "$DF_VLLM_LOG"
run_arm "DFLASH" "$DF_OUT"
curl -sf "http://127.0.0.1:${VLLM_PORT}/metrics" | grep -E "vllm:(prefix_cache|spec_decode|e2e_request|time_to_first|time_per_output)" > "${DF_OUT}/vllm_metrics_${JOB_ID}.txt" || true
stop_vllm

echo "=== Modal DFlash 2x2 benchmark completed cleanly ==="
