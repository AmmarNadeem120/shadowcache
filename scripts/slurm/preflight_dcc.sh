#!/usr/bin/env bash
# Zero-GPU DCC (Duke Compute Cluster) preflight script.
# Captures Slurm accounts/partitions/GPUs, storage, modules, and HF access,
# then commits & pushes results/preflight/dcc_preflight.txt to origin/main.
set -euo pipefail

mkdir -p results/preflight
OUT_FILE="results/preflight/dcc_preflight.txt"

{
  echo "=== Timestamp & Host ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname
  whoami
  groups || true

  echo ""
  echo "=== 1. Slurm User Associations (Accounts / Partitions / QOS / Limits) ==="
  sacctmgr -P show assoc user="$USER" format=User,Account,Partition,QOS,MaxJobs,MaxTRES,MaxTRESPerJob,GrpTRES 2>/dev/null || true

  echo ""
  echo "=== 2. GPU Partitions & GRES Summary ==="
  sinfo -o "%24P %6a %12l %5D %10t %40G %10m" | grep -iE "PARTITION|gpu|h200|h100|b200|a100|l40|rtx|scavenger|common" | head -n 120 || true

  echo ""
  echo "=== 3. High-End GPU Nodes (H200 / B200 / H100 / A100 / L40 / Blackwell) ==="
  sinfo -N -o "%24N %22P %10t %5c %10m %35G" | grep -iE "NODELIST|h200|b200|h100|a100|l40|6000|blackwell" | head -n 120 || true

  echo ""
  echo "=== 4. Storage & Scratch Quotas ==="
  df -h "/hpc/home/$USER" "/work/$USER" /hpc/group/coursesf26ece685 2>/dev/null || df -h "$HOME" "/work/$USER" 2>/dev/null || true

  echo ""
  echo "=== 5. Software Environment & Modules ==="
  which python3 uv conda mamba apptainer singularity git 2>/dev/null || true
  python3 --version 2>/dev/null || true
  if command -v module >/dev/null 2>&1 || [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh 2>/dev/null || true
    echo "--- module avail cuda ---"
    module -t avail cuda 2>&1 | head -n 40 || true
    echo "--- module avail python ---"
    module -t avail python 2>&1 | head -n 40 || true
  fi

  echo ""
  echo "=== 6. HuggingFace API Reachability ==="
  python3 -c "import urllib.request, json; r=urllib.request.urlopen('https://huggingface.co/api/models/mistralai/Mistral-Small-4-119B-2603-NVFP4', timeout=10); d=json.loads(r.read().decode()); print('HF_OK gated=', d.get('gated'))" 2>&1 || true
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "DCC preflight snapshot ($(hostname))" "$OUT_FILE"
