#!/usr/bin/env bash
#SBATCH --job-name=sc_ml3_675b
#SBATCH --partition=compsci-gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx_pro_6000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sc_ml3_675b_%j.out
#SBATCH --error=logs/sc_ml3_675b_%j.err

set -euo pipefail
mkdir -p logs results "/usr/project/xtmp/$USER/hf_cache"
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4"
VLLM_PORT=8000
PROXY_PORT=8080
RAY_PORT=6379

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_NODE="${NODES[0]}"
WORKER_NODE="${NODES[1]}"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"

echo "=== Starting 2-node Ray cluster: head=$HEAD_NODE ($HEAD_IP), worker=$WORKER_NODE ==="
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
  ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" --num-gpus=4 --block \
  > "logs/ray_head_${SLURM_JOB_ID}.log" 2>&1 &
sleep 10

srun --nodes=1 --ntasks=1 -w "$WORKER_NODE" \
  ray start --address="${HEAD_IP}:${RAY_PORT}" --num-gpus=4 --block \
  > "logs/ray_worker_${SLURM_JOB_ID}.log" 2>&1 &
sleep 10

echo "=== Launching stock vLLM for $MODEL on 2x4 Blackwell (768GB, TP=4 PP=2) ==="
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --enable-prefix-caching \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  > "logs/vllm_ml3_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true; ray stop --force 2>/dev/null || true' EXIT

echo "Waiting for 675B vLLM /health on port $VLLM_PORT (weight load takes several minutes)..."
for i in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM 675B ready after ${i} checks."
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. Check logs/vllm_ml3_${SLURM_JOB_ID}.log" >&2
    exit 1
  fi
  sleep 10
done

echo "=== Running ShadowCache Proxy Benchmark Sweep on Mistral Large 3 675B NVFP4 ==="
python3 -u -m benchmarks.bench_proxy \
  --upstream "http://127.0.0.1:${VLLM_PORT}" \
  --proxy-port "$PROXY_PORT" \
  --model "$MODEL" \
  --policies bypass lfu doc_lfu direct_only shadowcache \
  --workload predictable_sequences \
  --n-docs 8 --q-per-doc 4 --doc-chars 40000 \
  --semantic-cap 16 --prefix-cap 4 --window-size 256 \
  --n-requests 400 --warmup 100 --concurrency 4 --max-tokens 48 \
  --output-dir "results/mistral_large3_675b"
