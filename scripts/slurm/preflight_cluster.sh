#!/usr/bin/env bash
set -euo pipefail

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
