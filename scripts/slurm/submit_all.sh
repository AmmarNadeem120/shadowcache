#!/usr/bin/env bash
# Submit all ShadowCache flagship Mistral Blackwell benchmarks in parallel
# and push the job-ID / queue snapshot to origin/main.
set -euo pipefail

mkdir -p logs results/preflight
SNAP="results/preflight/submitted_jobs.txt"

JOBS=(
  "scripts/slurm/run_mistral_small4_119b.sbatch"
  "scripts/slurm/run_devstral2_123b.sbatch"
  "scripts/slurm/run_mistral_large3_675b_2node.sbatch"
  "scripts/slurm/run_mistral_large4_1t_2node.sbatch"
)

if [[ "${1:-}" == "--with-12bw" ]]; then
  JOBS+=("scripts/slurm/run_mistral_large4_1t_3node.sbatch")
fi

{
  echo "=== ShadowCache Parallel Submission ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname
  echo ""
  for script in "${JOBS[@]}"; do
    echo "Submitting $script ..."
    sbatch "$script"
  done
  echo ""
  echo "=== squeue -u $USER ==="
  squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %.18R" || true
} 2>&1 | tee "$SNAP"

bash scripts/slurm/git_sync_results.sh "Queued parallel Mistral Blackwell benchmark suite" "$SNAP"
