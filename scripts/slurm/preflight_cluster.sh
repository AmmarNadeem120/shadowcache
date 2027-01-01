#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/preflight
OUT_FILE="results/preflight/cluster_preflight.txt"

{
  echo "=== Timestamp & Host ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname

  echo ""
  echo "=== 1. Duke compsci-gpu Node & GRES Inventory ==="
  sinfo -Nel -p compsci-gpu || true

  echo ""
  echo "=== 2. Partition & User Limits ==="
  scontrol show partition compsci-gpu || true
  sacctmgr -n show assoc user="$USER" format=User,Partition,MaxTRESPerJob,MaxJobs 2>/dev/null || true

  echo ""
  echo "=== 3. Scratch Disk Headroom ==="
  df -h /usr/project/xtmp "$HOME" || true

  echo ""
  echo "=== 4. Python / vLLM / HuggingFace Model Preflight ==="
  if [ -f "$HOME/.venvs/semcache/bin/activate" ]; then
    source "$HOME/.venvs/semcache/bin/activate"
  fi
  export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
  mkdir -p "$HF_HOME"
  python3 scripts/preflight_mistral.py
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "Cluster preflight snapshot ($(hostname))" "$OUT_FILE"
