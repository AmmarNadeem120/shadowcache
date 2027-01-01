#!/usr/bin/env bash
# One-command DCC bootstrap + 1x H200 test job submission (with automatic partition check).
set -euo pipefail

mkdir -p logs results/preflight

if [ ! -f "/work/$USER/.venvs/shadowcache/bin/activate" ]; then
  bash scripts/slurm/setup_dcc_env.sh
else
  echo "[dcc_setup_and_test] Reusing existing venv at /work/$USER/.venvs/shadowcache"
fi

SNAP="results/preflight/dcc_test_submit.txt"
{
  echo "=== DCC Test Job Submission: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  SUBMITTED=0
  for PART in scavenger-h200 h200-shared; do
    echo "Trying partition=$PART (--gres=gpu:h200:1) ..."
    if OUT=$(sbatch --partition="$PART" scripts/slurm/test_dcc_h200.sbatch 2>&1); then
      echo "SUCCESS ($PART): $OUT"
      SUBMITTED=1
      break
    else
      echo "REJECTED ($PART): $OUT"
    fi
  done

  if [ "$SUBMITTED" -eq 0 ]; then
    echo "No H200 partition accepted account coursesf26ece685; checking allowed partitions via sinfo..."
    scontrol show partition scavenger-h200 h200-shared scavenger-gpu gpu-common 2>&1 || true
  fi

  echo ""
  echo "=== squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.16P %.20j %.8T %.10M %.6D %.20R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "DCC 1x H200 test submission snapshot" "$SNAP"
