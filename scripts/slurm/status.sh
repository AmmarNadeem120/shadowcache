#!/usr/bin/env bash
# Capture live Slurm queue, estimated start times, recent sacct history, and active log tails,
# then commit & push to origin/main so results can be pulled cleanly.
set -euo pipefail

mkdir -p results/preflight
HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
OUT_FILE="results/preflight/status_${HOST_SHORT}.txt"

{
  echo "=== Cluster Status Snapshot: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $HOST_SHORT ==="

  echo ""
  echo "=== 1. Active Queue (squeue -u $USER) ==="
  squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %.22b %.22R" || true

  echo ""
  echo "=== 2. Estimated Start Times (squeue -u $USER --start) ==="
  squeue -u "$USER" --start -o "%.10i %.18j %.8T %.20S %.6D %.22R" || true

  echo ""
  echo "=== 3. Recent Job History (sacct today) ==="
  sacct -u "$USER" --starttime=today -n -X -o "JobID%12,JobName%20,Partition%15,State%14,Elapsed%12,ExitCode%8" 2>/dev/null | tail -n 25 || true

  echo ""
  echo "=== 4. Tail of Most Recent Active Logs ==="
  if [ -d logs ]; then
    for f in $(ls -t logs/sc_*.out logs/vllm_*.log 2>/dev/null | head -n 4); do
      echo "--- $f (last 15 lines) ---"
      tail -n 15 "$f" 2>/dev/null || true
    done
  fi
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "Status snapshot ($HOST_SHORT)" "$OUT_FILE"
