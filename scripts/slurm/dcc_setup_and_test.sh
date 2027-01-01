#!/usr/bin/env bash
# Probe which DCC GPU partitions allow account coursesf26ece685, then submit H200 jobs if allowed.
set -euo pipefail

mkdir -p logs results/preflight
SNAP="results/preflight/dcc_test_submit.txt"

TARGET_SCRIPTS=("scripts/slurm/test_dcc_h200.sbatch")
if [[ "${1:-}" == "--all" ]]; then
  TARGET_SCRIPTS=(
    "scripts/slurm/test_dcc_h200.sbatch"
    "scripts/slurm/run_dcc_devstral2_123b_h200.sbatch"
    "scripts/slurm/run_dcc_ml3_675b_h200.sbatch"
  )
fi

{
  echo "=== DCC Partition Probe & Submission: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "--- Partition AllowAccounts / AllowGroups ---"
  for P in scavenger scavenger-h200 h200-shared scavenger-gpu gpu-common; do
    echo ">>> $P"
    scontrol show partition "$P" 2>&1 | grep -E "PartitionName|Allow|Deny|State|MaxTime|TRES" || true
  done

  echo ""
  echo "--- Testing H200 submission on partition=scavenger ---"
  CHOSEN_PART=""
  for PART in scavenger scavenger-h200 h200-shared; do
    echo "Trying sbatch --partition=$PART ${TARGET_SCRIPTS[0]} ..."
    if OUT=$(sbatch --partition="$PART" "${TARGET_SCRIPTS[0]}" 2>&1); then
      echo "SUCCESS ($PART): $OUT"
      CHOSEN_PART="$PART"
      break
    else
      echo "REJECTED ($PART): $OUT"
    fi
  done

  if [ -n "$CHOSEN_PART" ] && [ "${#TARGET_SCRIPTS[@]}" -gt 1 ]; then
    for s in "${TARGET_SCRIPTS[@]:1}"; do
      echo "Submitting $s on $CHOSEN_PART ..."
      sbatch --partition="$CHOSEN_PART" "$s" || true
    done
  elif [ -z "$CHOSEN_PART" ]; then
    echo ""
    echo "--- Testing dry-run (--test-only) on scavenger-gpu & gpu-common ---"
    sbatch --test-only --account=coursesf26ece685 --partition=scavenger-gpu --gres=gpu:6000_ada:1 --mem=32G --time=00:10:00 --wrap="nvidia-smi" 2>&1 || true
    sbatch --test-only --account=coursesf26ece685 --partition=scavenger-gpu --gres=gpu:a6000:1 --mem=32G --time=00:10:00 --wrap="nvidia-smi" 2>&1 || true
    sbatch --test-only --account=coursesf26ece685 --partition=gpu-common --gres=gpu:5000_ada:1 --mem=32G --time=00:10:00 --wrap="nvidia-smi" 2>&1 || true
  fi

  echo ""
  echo "=== squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.16P %.20j %.8T %.10M %.6D %.20R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "DCC partition probe & submission snapshot" "$SNAP"
