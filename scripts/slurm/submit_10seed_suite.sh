#!/usr/bin/env bash
# Submit the 10-seed (seeds 42..51) ShadowCache benchmark suite on CSL or DCC
# for arXiv v2 / MLSys paired statistical rigor (df=9, 95% CI, Wilcoxon).
#
# Usage:
#   bash scripts/slurm/submit_10seed_suite.sh                # fast 1x-4x GPU jobs (preserves queued 8-GPU priority)
#   bash scripts/slurm/submit_10seed_suite.sh --include-8gpu # also submit 10-seed 8-GPU 675B / 1T jobs
#   bash scripts/slurm/submit_10seed_suite.sh --include-h200 # on DCC, also submit 8x H200 675B & 123B jobs
set -euo pipefail

INCLUDE_8GPU=0
INCLUDE_H200=0
for arg in "$@"; do
  case "$arg" in
    --include-8gpu) INCLUDE_8GPU=1 ;;
    --include-h200) INCLUDE_H200=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p logs results/preflight
HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
OUT_FILE="results/preflight/submitted_10seed_${HOST_SHORT}.txt"

if [ -d "/work/$USER" ]; then
  CLUSTER="DCC"
else
  CLUSTER="CSL"
fi

{
  echo "=== ShadowCache 10-Seed Suite Submission ($CLUSTER / $HOST_SHORT) ==="
  echo "Timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Seeds:     ${SHADOWCACHE_SEEDS:-42 43 44 45 46 47 48 49 50 51}"
  echo ""

  if [ "$CLUSTER" = "CSL" ]; then
    echo "Submitting 10-seed Mistral-Small-4-119B-NVFP4 (1x Blackwell, MLA block_size=64, C_p=4)..."
    sbatch scripts/slurm/run_mistral_small4_119b.sbatch

    echo "Submitting 10-seed Devstral-2-123B-FP8 (2x Blackwell, TP=2, FP8 KV, C_p=4)..."
    sbatch scripts/slurm/run_devstral2_123b.sbatch

    if [ "$INCLUDE_8GPU" -eq 1 ]; then
      echo "Submitting 10-seed Mistral-Large-3-675B-NVFP4 (2x4 Blackwell, TP=4 PP=2, MLA block_size=64)..."
      sbatch scripts/slurm/run_mistral_large3_675b_2node.sbatch

      echo "Submitting 10-seed Mistral-Large-4-1T-NVFP4 (2x4 Blackwell, TP=4 PP=2, MLA block_size=64)..."
      sbatch scripts/slurm/run_mistral_large4_1t_2node.sbatch
    else
      echo "(Skipped 8-GPU 675B/1T to keep existing queued jobs intact; pass --include-8gpu to submit 10-seed 8-GPU runs too.)"
    fi
  else
    echo "Submitting 10-seed Mistral-Small-4-119B-FP8 (4x RTX 6000 Ada, TP=4, MLA block_size=64)..."
    sbatch scripts/slurm/run_dcc_ms4_119b_ada.sbatch

    echo "Submitting 10-seed Devstral-2-123B-FP8 (4x RTX 6000 Ada, TP=4, FP8 KV)..."
    sbatch scripts/slurm/run_dcc_devstral2_123b_ada.sbatch

    if [ "$INCLUDE_H200" -eq 1 ]; then
      echo "Submitting 10-seed Devstral-2-123B-FP8 (8x H200, TP=8, BF16 KV)..."
      sbatch scripts/slurm/run_dcc_devstral2_123b_h200.sbatch

      echo "Submitting 10-seed Mistral-Large-3-675B-FP8 (8x H200, TP=8, MLA block_size=64)..."
      sbatch scripts/slurm/run_dcc_ml3_675b_h200.sbatch
    fi
  fi

  echo ""
  echo "=== Queue & Estimated Start Times ==="
  squeue -u "$USER" --start -o "%.10i %.16j %.8T %.20S %.24b %R" || true

  if [ "$CLUSTER" = "CSL" ]; then
    echo ""
    echo "=== Blackwell Node Availability ==="
    sinfo -p compsci-gpu -N -o "%.24N %.10T %.26G %e" 2>/dev/null | grep rtx_pro_6000 || true
  fi
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "Submit 10-seed suite ($CLUSTER / $HOST_SHORT)" "$OUT_FILE" || true
