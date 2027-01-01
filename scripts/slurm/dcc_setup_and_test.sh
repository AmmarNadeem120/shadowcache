#!/usr/bin/env bash
# One-command DCC bootstrap + H200 benchmark submission (1x H200 test by default, or --all for 119B + 123B + 675B FP8).
set -euo pipefail

mkdir -p logs results/preflight

if [ ! -f "/work/$USER/.venvs/shadowcache/bin/activate" ]; then
  bash scripts/slurm/setup_dcc_env.sh
else
  echo "[dcc_setup_and_test] Reusing existing venv at /work/$USER/.venvs/shadowcache"
fi

TARGET_SCRIPTS=("scripts/slurm/test_dcc_h200.sbatch")
if [[ "${1:-}" == "--all" ]]; then
  TARGET_SCRIPTS=(
    "scripts/slurm/test_dcc_h200.sbatch"
    "scripts/slurm/run_dcc_devstral2_123b_h200.sbatch"
    "scripts/slurm/run_dcc_ml3_675b_h200.sbatch"
  )
fi

SNAP="results/preflight/dcc_test_submit.txt"
{
  echo "=== DCC H200 Submission: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  CHOSEN_PART=""
  for PART in scavenger-h200 h200-shared; do
    echo "Testing partition=$PART with ${TARGET_SCRIPTS[0]} ..."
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
    echo "No H200 partition accepted account coursesf26ece685; dumping partition configs:"
    scontrol show partition scavenger-h200 h200-shared scavenger-gpu gpu-common 2>&1 || true
  fi

  echo ""
  echo "=== squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.16P %.20j %.8T %.10M %.6D %.20R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "DCC H200 submission snapshot" "$SNAP"
