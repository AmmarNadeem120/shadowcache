#!/usr/bin/env bash
#SBATCH --job-name=sc_modal_df_h200
#SBATCH --account=coursesf26ece685
#SBATCH --partition=scavenger-h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/sc_modal_df_h200_%j.out
#SBATCH --error=logs/sc_modal_df_h200_%j.err

# Self-contained 2x2 Modal Labs DFlash + ShadowCache benchmark on 1x NVIDIA H200 (141 GB HBM3e).
# Arm 1: Autoregressive Qwen/Qwen3.5-27B (no DFlash)
# Arm 2: DFlash Qwen/Qwen3.5-27B + modal-labs/Qwen3.5-27B-DFlash
# Auto-commits and pushes extras/modal_dflash/results_h200/ to origin/main on exit.
set -euo pipefail

WORK_ROOT="/work/$USER"
ROOT_OUT="extras/modal_dflash/results_h200"
AR_OUT="${ROOT_OUT}/ar_baseline"
DF_OUT="${ROOT_OUT}/dflash"
mkdir -p logs "$AR_OUT" "$DF_OUT" "${WORK_ROOT}/hf_cache"

JOB_ID="${SLURM_JOB_ID:-local}"
VLLM_PID=""
AR_VLLM_LOG="logs/vllm_modal_h200_ar_${JOB_ID}.log"
DF_VLLM_LOG="logs/vllm_modal_h200_df_${JOB_ID}.log"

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
  bash scripts/slurm/git_sync_results.sh "Results: DCC 1x H200 Modal DFlash 27B 2x2 (job ${JOB_ID}, rc=${rc})" "$ROOT_OUT" || true
  exit "$rc"
}
trap cleanup_and_push EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv | tee "${ROOT_OUT}/gpu_info_${JOB_ID}.csv"
module load cuda/13.3 2>/dev/null || module load cuda/12.8 2>/dev/null || true
source "${WORK_ROOT}/.venvs/shadowcache/bin/activate"

export HF_HOME="${WORK_ROOT}/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export FLASHINFER_WORKSPACE_BASE="${WORK_ROOT}/flashinfer_cache"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL="Qwen/Qwen3.5-27B"
DRAFTER="modal-labs/Qwen3.5-27B-DFlash"
SEEDS="${MODAL_DFLASH_SEEDS:-42 43 44 45 46}"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18200 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))
KV_BLOCKS="$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 64 --concurrency 4)"
echo "=== DCC 1x H200 Modal DFlash 2x2: model=${MODEL}, drafter=${DRAFTER}, kv_blocks=${KV_BLOCKS}, seeds=${SEEDS} ==="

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

echo "=== DCC 1x H200 Modal DFlash 2x2 benchmark completed cleanly ==="
