#!/usr/bin/env bash
#SBATCH --job-name=sc_live_mistral
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sc_live_mistral_%j.out
#SBATCH --error=logs/sc_live_mistral_%j.err

# Boot stock vLLM serving Mistral-Small-4-119B-2603-NVFP4 behind ShadowCache's
# live interactive OpenAI Proxy + Web Console (/ui).
# Tunnel from your laptop using the ssh -L command pushed to results/preflight/live_endpoint.txt.
set -euo pipefail
mkdir -p logs results/preflight "/usr/project/xtmp/$USER/hf_cache"

module load cuda/cuda-13.0 2>/dev/null || module load cuda/13.0 2>/dev/null || module load cuda/cuda-12.9 2>/dev/null || true
export NVCC_APPEND_FLAGS="-allow-unsupported-compiler"
if [ -x /usr/bin/g++-14 ]; then export CUDAHOSTCXX=/usr/bin/g++-14; fi
source "$HOME/.venvs/semcache/bin/activate"

export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NVFP4_GEMM_BACKEND=cutlass
export VLLM_USE_FLASHINFER_MOE_FP4=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL="mistralai/Mistral-Small-4-119B-2603-NVFP4"
VLLM_PORT=18800
PROXY_PORT=18880
NODE_HOST="$(hostname)"

KV_BLOCKS=$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 16 --concurrency 4)
vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --num-gpu-blocks-override "$KV_BLOCKS" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  > "logs/vllm_live_${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 720); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited during startup. Check logs/vllm_live_${SLURM_JOB_ID:-local}.log" >&2
    exit 1
  fi
  sleep 5
done

cat > results/preflight/live_endpoint.txt <<EOF
LIVE MISTRAL + SHADOWCACHE CONSOLE READY
Model: $MODEL
Node:  $NODE_HOST
Port:  $PROXY_PORT
Tunnel from your laptop:
  ssh -N -L 8080:${NODE_HOST}:${PROXY_PORT} ${USER}@login.cs.duke.edu
Then open in your browser:
  http://127.0.0.1:8080/ui
EOF
bash scripts/slurm/git_sync_results.sh "Live Mistral + ShadowCache UI endpoint ready ($NODE_HOST)" results/preflight/live_endpoint.txt || true

exec python3 -m shadowcache.cli serve \
  --upstream "http://127.0.0.1:${VLLM_PORT}" \
  --host 0.0.0.0 --port "$PROXY_PORT" \
  --policy shadowcache --semantic-cap 16 --prefix-cap 4 --window-size 256 --eval-interval 1
