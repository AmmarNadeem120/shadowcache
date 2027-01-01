#!/usr/bin/env bash
#SBATCH --job-name=sc_ml4_1t_8bw
#SBATCH --partition=compsci-gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx_pro_6000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sc_ml4_1t_8bw_%j.out
#SBATCH --error=logs/sc_ml4_1t_8bw_%j.err

# Mistral-Large-4-1T-A52B-NVFP4 (~610 GB weights) on 2x4 Blackwell (768 GB VRAM, TP=4 PP=2)
# Uses --kv-cache-dtype fp8 to double KV headroom in the ~158 GB remaining VRAM.
# Requires: accepted license on Hugging Face + HF_TOKEN exported in environment (or ~/.cache/huggingface/token).
set -euo pipefail
OUT_DIR="results/mistral_large4_1t_8bw"
mkdir -p logs "$OUT_DIR" "/usr/project/xtmp/$USER/hf_cache"

VLLM_LOG="logs/vllm_ml4_8bw_${SLURM_JOB_ID:-local}.log"
BENCH_LOG="$OUT_DIR/bench_stdout_${SLURM_JOB_ID:-local}.log"
VLLM_PID=""

cleanup_and_push() {
  local rc=$?
  if [ -n "$VLLM_PID" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
  fi
  ray stop --force 2>/dev/null || true
  if [ -f "$VLLM_LOG" ]; then
    tail -n 300 "$VLLM_LOG" > "$OUT_DIR/vllm_tail_${SLURM_JOB_ID:-local}.log" || true
  fi
  echo "exit_code=${rc} job_id=${SLURM_JOB_ID:-local} host=$(hostname) finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$OUT_DIR/run_status_${SLURM_JOB_ID:-local}.txt"
  bash scripts/slurm/git_sync_results.sh \
    "Results: Mistral-Large-4-1T 8xBW (job ${SLURM_JOB_ID:-local}, rc=${rc})" "$OUT_DIR" || true
  exit "$rc"
}
trap cleanup_and_push EXIT

module load cuda/cuda-13.0 2>/dev/null || module load cuda/13.0 2>/dev/null || module load cuda/cuda-12.9 2>/dev/null || true
export NVCC_APPEND_FLAGS="-allow-unsupported-compiler"
if [ -x /usr/bin/gcc-14 ] && [ -x /usr/bin/g++-14 ]; then export CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14; fi
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/usr/project/xtmp/$USER/flashinfer_cache"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv | tee "$OUT_DIR/gpu_info_${SLURM_JOB_ID:-local}.csv"

MODEL="mistralai/Mistral-Large-4-1T-A52B-NVFP4"
JOB_OFFSET=$(( ${SLURM_JOB_ID:-100} % 1000 ))
VLLM_PORT=$(( 18000 + JOB_OFFSET * 2 ))
PROXY_PORT=$(( VLLM_PORT + 1 ))
RAY_PORT=$(( 26000 + JOB_OFFSET ))

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_NODE="${NODES[0]}"
WORKER_NODE="${NODES[1]}"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"

echo "=== Starting 2-node Ray cluster: head=$HEAD_NODE ($HEAD_IP), worker=$WORKER_NODE ==="
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
  ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" --num-gpus=4 --object-store-memory=8000000000 --block \
  > "logs/ray_head_ml4_${SLURM_JOB_ID:-local}.log" 2>&1 &
sleep 10

srun --nodes=1 --ntasks=1 -w "$WORKER_NODE" \
  ray start --address="${HEAD_IP}:${RAY_PORT}" --num-gpus=4 --object-store-memory=8000000000 --block \
  > "logs/ray_worker_ml4_${SLURM_JOB_ID:-local}.log" 2>&1 &
sleep 10
export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"

echo "=== Launching stock vLLM for $MODEL on 2x4 Blackwell (768GB, TP=4 PP=2, FP8 KV) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --num-gpu-blocks-override "$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 64 --concurrency 4)" \
  --load-format mistral \
  --config-format mistral \
  --tokenizer-mode mistral \
  --dtype bfloat16 \
  --kernel-config '{"enable_flashinfer_autotune": false}' \
  --max-model-len 32768 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

echo "Waiting for 1T vLLM /health on port $VLLM_PORT..."
READY=0
for i in $(seq 1 1080); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM 1T ready after ${i} checks."
    READY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. See $VLLM_LOG" >&2
    exit 1
  fi
  sleep 10
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: Timed out waiting for 1T vLLM /health" >&2
  exit 1
fi

echo "=== Running ShadowCache Proxy Benchmark Sweep on Mistral Large 4 1T NVFP4 ==="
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
