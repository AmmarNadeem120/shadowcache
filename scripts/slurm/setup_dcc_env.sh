#!/usr/bin/env bash
# Bootstrap Python 3.12 + vLLM + ShadowCache strictly inside /work/$USER
# so /hpc/home/$USER (25 GiB quota) stays untouched.
set -euo pipefail

WORK_ROOT="/work/$USER"
VENV_DIR="$WORK_ROOT/.venvs/shadowcache"
export UV_CACHE_DIR="$WORK_ROOT/.cache/uv"
export PIP_CACHE_DIR="$WORK_ROOT/.cache/pip"
export UV_PYTHON_INSTALL_DIR="$WORK_ROOT/.cache/uv-python"
export HF_HOME="$WORK_ROOT/hf_cache"
mkdir -p "$WORK_ROOT/.venvs" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$HF_HOME" results/preflight

LOG="results/preflight/dcc_env_setup.txt"
{
  echo "=== DCC Env Setup Start: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) ==="
  if ! command -v uv >/dev/null 2>&1; then
    export UV_INSTALL_DIR="$WORK_ROOT/.local/bin"
    mkdir -p "$UV_INSTALL_DIR"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$UV_INSTALL_DIR:$PATH"
  fi
  echo "uv version: $(uv --version)"

  uv venv --python 3.12 "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  python3 --version

  # Install vLLM + Mistral stack + ShadowCache deps (all cached under /work)
  uv pip install --upgrade pip
  uv pip install vllm mistral-common numba faiss-cpu sentence-transformers nvidia-ml-py datasets fastapi "uvicorn[standard]" httpx pytest
  uv pip install --no-deps -e .

  echo "=== Installed Versions ==="
  python3 -c "
for pkg in ['torch','vllm','mistral_common','numba','faiss','sentence_transformers','fastapi','httpx','pynvml']:
    try:
        m = __import__(pkg)
        print(f'{pkg}: {getattr(m, \"__version__\", \"ok\")}')
    except Exception as e:
        print(f'{pkg}: ERR ({e})')
"
  echo "=== Home Quota Check ==="
  df -h "/hpc/home/$USER" "/work/$USER" || true
  echo "=== DCC Env Setup Complete ==="
} 2>&1 | tee "$LOG"

bash scripts/slurm/git_sync_results.sh "DCC Python 3.12 + vLLM environment setup" "$LOG"
