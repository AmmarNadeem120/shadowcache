#!/usr/bin/env bash
# Check live Blackwell availability on Duke CSL (fitz-45..49), submit aligned NVFP4/FP8
# benchmarks in parallel, and push the queue snapshot to origin/main.
#
# Usage:
#   bash scripts/slurm/submit_all.sh                 # Default split: 119B NVFP4 + 675B NVFP4 + 1T NVFP4 (leaves 123B FP8 to DCC Ada!)
#   bash scripts/slurm/submit_all.sh --all-models    # Also include Devstral-2-123B FP8 on 2x Blackwell
#   bash scripts/slurm/submit_all.sh --large-only    # Only 675B NVFP4 + 1T NVFP4 (8x Blackwell)
set -euo pipefail

mkdir -p logs results/preflight
SNAP="results/preflight/submitted_jobs.txt"

MODE="${1:-split}"
if [[ "$MODE" == "--all-models" ]]; then
  JOBS=(
    "scripts/slurm/run_mistral_small4_119b.sbatch"
    "scripts/slurm/run_devstral2_123b.sbatch"
    "scripts/slurm/run_mistral_large3_675b_2node.sbatch"
    "scripts/slurm/run_mistral_large4_1t_2node.sbatch"
  )
elif [[ "$MODE" == "--large-only" ]]; then
  JOBS=(
    "scripts/slurm/run_mistral_large3_675b_2node.sbatch"
    "scripts/slurm/run_mistral_large4_1t_2node.sbatch"
  )
else
  # Default cross-cluster split: CSL Blackwells focus on native NVFP4 (119B, 675B, 1T),
  # while DCC 4x RTX 6000 Ada runs 119B FP8 + Devstral-2-123B FP8 in parallel.
  JOBS=(
    "scripts/slurm/run_mistral_small4_119b.sbatch"
    "scripts/slurm/run_mistral_large3_675b_2node.sbatch"
    "scripts/slurm/run_mistral_large4_1t_2node.sbatch"
  )
fi

{
  echo "=== ShadowCache CSL Blackwell Availability & Submission (mode=$MODE) ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname

  echo ""
  echo "=== 1. Live Blackwell Nodes (fitz-45..49, 20x RTX PRO 6000 96GB) ==="
  sinfo -N -p compsci-gpu -n "compsci-cluster-fitz-[45-49]" -o "%26N %10t %6c %10m %28G" || true

  echo ""
  echo "=== 2. Current Jobs Using Blackwell Nodes ==="
  squeue -p compsci-gpu -w "compsci-cluster-fitz-[45-49]" -o "%.10i %.10u %.18j %.8T %.10M %.6D %.22b %.22R" || true

  echo ""
  echo "=== 3. Submitting Jobs ==="
  for script in "${JOBS[@]}"; do
    echo "Submitting $script ..."
    sbatch "$script"
  done

  echo ""
  echo "=== 4. squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %.22R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "CSL Blackwell aligned submission ($MODE)" "$SNAP"
