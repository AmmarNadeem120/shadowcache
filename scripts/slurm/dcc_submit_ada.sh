#!/usr/bin/env bash
# Check live RTX 6000 Ada GPU availability on DCC scavenger-gpu and submit both
# Mistral-Small-4-119B FP8 and Devstral-2-123B FP8 in parallel.
set -euo pipefail

mkdir -p logs results/preflight
SNAP="results/preflight/dcc_ada_submit.txt"

{
  echo "=== DCC RTX 6000 Ada Availability & Parallel Submission ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname

  echo ""
  echo "=== 1. Live 6000 Ada Nodes in scavenger-gpu ==="
  sinfo -N -p scavenger-gpu -o "%32N %10t %6c %10m %36G" | grep -iE "NODELIST|6000_ada|a6000" || true

  echo ""
  echo "=== 2. Running/Pending Jobs on 6000 Ada Nodes ==="
  squeue -p scavenger-gpu -o "%.10i %.10u %.18j %.8T %.10M %.18b %.26R" | grep -iE "JOBID|6000|a6000|$USER" | head -n 40 || true

  echo ""
  echo "=== 3. Checking Estimated Start Times (--test-only) ==="
  for GRES in "gpu:6000_ada:4" "gpu:6000_ada_generation:4"; do
    echo ">>> $GRES"
    sbatch --test-only --account=coursesf26ece685 --partition=scavenger-gpu --gres="$GRES" --cpus-per-task=24 --mem=192G --time=06:00:00 --wrap="nvidia-smi" 2>&1 || true
  done

  echo ""
  echo "=== 4. Submitting Mistral-Small-4-119B FP8 & Devstral-2-123B FP8 ==="
  # Put 119B on gpu:6000_ada:4 and 123B on gpu:6000_ada_generation:4 (falls back to gpu:6000_ada:4 if rejected)
  sbatch --gres="gpu:6000_ada:4" scripts/slurm/run_dcc_ms4_119b_ada.sbatch || true
  if ! sbatch --gres="gpu:6000_ada_generation:4" scripts/slurm/run_dcc_devstral2_123b_ada.sbatch 2>&1; then
    echo "Fallback: submitting Devstral-2-123B on gpu:6000_ada:4 ..."
    sbatch --gres="gpu:6000_ada:4" scripts/slurm/run_dcc_devstral2_123b_ada.sbatch || true
  fi

  echo ""
  echo "=== 5. squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.16P %.20j %.8T %.10M %.6D %.18b %.22R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "DCC 4x 6000 Ada parallel submission (119B + 123B FP8)" "$SNAP"
