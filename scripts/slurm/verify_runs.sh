#!/usr/bin/env bash
# Audit active/queued ShadowCache jobs, live vLLM/bench logs, and HF weight prefetch progress
# on either CSL or DCC, then auto-commit & push results/preflight/verify_<host>.txt.
set -euo pipefail

mkdir -p results/preflight
HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
OUT_FILE="results/preflight/verify_${HOST_SHORT}.txt"

if [ -d "/work/$USER" ]; then
  HF_DIR="/work/$USER/hf_cache"
  PREFETCH_LOG="/work/$USER/prefetch_dcc.log"
else
  HF_DIR="/usr/project/xtmp/$USER/hf_cache"
  PREFETCH_LOG="/usr/project/xtmp/$USER/prefetch_csl.log"
fi

{
  echo "=== ShadowCache Run Audit: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $HOST_SHORT ==="

  echo ""
  echo "=== 1. Active & Pending ShadowCache Jobs ==="
  squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %.24b %.20S %.18R" || true

  echo ""
  echo "=== 2. Job Config Audit (scontrol show job for sc_* jobs) ==="
  for JID in $(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^sc_/ {print $1}'); do
    echo ">>> Job $JID"
    scontrol show job "$JID" 2>&1 | grep -E "JobId=|JobState=|RunTime=|StartTime=|NodeList=|ReqTRES=|AllocTRES=|Command=" || true
  done

  echo ""
  echo "=== 3. HF Weight Cache Footprint ($HF_DIR) ==="
  if [ -d "$HF_DIR/hub" ]; then
    du -sh "$HF_DIR"/hub/models--mistralai--* 2>/dev/null || echo "(no mistralai models cached yet)"
  else
    echo "($HF_DIR/hub not created yet)"
  fi

  echo ""
  echo "=== 4. Background Prefetch Status ==="
  pgrep -af "snapshot_download" 2>/dev/null || echo "(no active snapshot_download process)"
  if [ -f "$PREFETCH_LOG" ]; then
    echo "--- Tail of $PREFETCH_LOG ---"
    tail -n 15 "$PREFETCH_LOG" | tr '\r' '\n' | tail -n 15 || true
  else
    echo "($PREFETCH_LOG not found)"
  fi

  echo ""
  echo "=== 5. Latest vLLM & Benchmark Log Tails ==="
  for f in $(ls -t logs/vllm_*.log results/*/bench_stdout_*.log logs/sc_*.out 2>/dev/null | head -n 6); do
    echo "--- $f (last 20 lines) ---"
    tail -n 20 "$f" 2>/dev/null | tr '\r' '\n' | tail -n 20 || true
  done

  echo ""
  echo "=== 6. Saved CSV/JSON Result Files ==="
  find results -maxdepth 3 \( -name "*.csv" -o -name "*.json" -o -name "run_status_*.txt" \) -ls 2>/dev/null || true
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "Run verification audit ($HOST_SHORT)" "$OUT_FILE"
