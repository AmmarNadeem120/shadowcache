#!/usr/bin/env bash
# Zero-GPU pre-run readiness check (and optional --fix auto-heal) for CSL and DCC.
# Verifies venv, vLLM/FlashInfer/Ray/NarrativeQA imports, HF auth & gated model access,
# scratch disk headroom, end-to-end mock bench_proxy smoke test, Slurm queue, and git push.
# Commits & pushes results/preflight/ready_<host>.txt to origin/main automatically.
#
# Usage:
#   bash scripts/slurm/check_ready.sh          # audit only
#   bash scripts/slurm/check_ready.sh --fix    # auto-install missing flashinfer-jit-cache if broken
set -uo pipefail

DO_FIX=0
if [ "${1:-}" = "--fix" ]; then
  DO_FIX=1
fi

mkdir -p results/preflight logs
HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
OUT_FILE="results/preflight/ready_${HOST_SHORT}.txt"

if [ -d "/work/$USER" ]; then
  CLUSTER="DCC"
  VENV_DIR="/work/$USER/.venvs/shadowcache"
  HF_DIR="/work/$USER/hf_cache"
  MODELS=(
    "mistralai/Mistral-Small-4-119B-2603"
    "mistralai/Devstral-2-123B-Instruct-2512"
  )
  MIN_FREE_GB=150
else
  CLUSTER="CSL"
  VENV_DIR="$HOME/.venvs/semcache"
  HF_DIR="/usr/project/xtmp/$USER/hf_cache"
  MODELS=(
    "mistralai/Mistral-Small-4-119B-2603-NVFP4"
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4"
    "mistralai/Mistral-Large-4-1T-A52B-NVFP4"
  )
  MIN_FREE_GB=500
fi

FAILS=0
WARNS=0
pass() { echo "[PASS] $*"; }
warn() { echo "[WARN] $*"; WARNS=$((WARNS + 1)); }
fail() { echo "[FAIL] $*"; FAILS=$((FAILS + 1)); }

{
  echo "=== ShadowCache Pre-Run Readiness Check ($CLUSTER / $HOST_SHORT) ==="
  echo "Timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Repo HEAD: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "Venv:      $VENV_DIR"
  echo "HF_HOME:   $HF_DIR"
  echo ""

  echo "--- 1. Virtualenv & Python Stack ---"
  if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1090
    source "$VENV_DIR/bin/activate"
    pass "Activated $VENV_DIR ($(python3 --version 2>&1))"
  else
    fail "Missing virtualenv at $VENV_DIR"
  fi

  export HF_HOME="$HF_DIR"
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
  export TOKENIZERS_PARALLELISM=false

  # Check flashinfer + flashinfer_jit_cache + flashinfer_cubin version alignment
  if ! python3 -c "import importlib.metadata as md, flashinfer, flashinfer_jit_cache; v=flashinfer.__version__; jc=flashinfer_jit_cache.__version__; cb=md.version('flashinfer-cubin'); assert jc==v and cb==v, f'mismatch fi={v} jc={jc} cubin={cb}'" 2>/dev/null; then
    if [ "$DO_FIX" -eq 1 ]; then
      echo "[INFO] --fix enabled: aligning flashinfer-jit-cache & flashinfer-cubin with flashinfer-python..."
      FI_VER="$(python3 -c 'import flashinfer; print(flashinfer.__version__)' 2>/dev/null || echo '')"
      if [ -n "$FI_VER" ]; then
        pip install --quiet "flashinfer-jit-cache==$FI_VER" "flashinfer-cubin==$FI_VER" --extra-index-url https://flashinfer.ai/whl/cu130 || vllm download-kernels || true
      else
        pip install --quiet flashinfer-jit-cache flashinfer-cubin --extra-index-url https://flashinfer.ai/whl/cu130 || vllm download-kernels || true
      fi
    fi
  fi

  python3 - <<'PY'
import importlib, sys

checks = [
    ("vllm", True),
    ("torch", True),
    ("mistral_common", True),
    ("flashinfer", True),
    ("flashinfer_jit_cache", True),
    ("ray", True),
    ("fastapi", True),
    ("uvicorn", True),
    ("httpx", True),
    ("numpy", True),
    ("numba", False),
    ("datasets", True),
    ("pynvml", False),
    ("shadowcache.proxy", True),
    ("benchmarks.bench_proxy", True),
]
rc = 0
for mod_name, required in checks:
    try:
        m = importlib.import_module(mod_name)
        ver = getattr(m, "__version__", "ok")
        if mod_name == "flashinfer_jit_cache" and not hasattr(m, "__version__"):
            raise AttributeError("module 'flashinfer_jit_cache' has no attribute '__version__'")
        print(f"[PASS] import {mod_name} ({ver})")
    except Exception as exc:
        tag = "FAIL" if required else "WARN"
        print(f"[{tag}] import {mod_name}: {exc}")
        if required:
            rc = 1
try:
    import importlib.metadata as md, flashinfer
    fi_v = flashinfer.__version__
    cb_v = md.version("flashinfer-cubin")
    jc_v = md.version("flashinfer-jit-cache")
    if cb_v != fi_v or jc_v != fi_v:
        print(f"[WARN] FlashInfer version mismatch: python={fi_v} cubin={cb_v} jit-cache={jc_v} (run with --fix)")
    else:
        print(f"[PASS] FlashInfer kernels aligned ({fi_v})")
except Exception as exc:
    print(f"[WARN] FlashInfer kernel alignment check: {exc}")
sys.exit(rc)
PY
  if [ $? -ne 0 ]; then
    FAILS=$((FAILS + 1))
  fi

  echo ""
  echo "--- 2. KV Block Calculator & CUDA Toolchain ---"
  if KV_BLOCKS="$(python3 scripts/calc_kv_blocks.py --doc-tokens 12500 --prefix-cap 4 --block-size 16 --concurrency 4 2>&1)"; then
    pass "calc_kv_blocks.py -> $KV_BLOCKS blocks"
  else
    fail "calc_kv_blocks.py failed: $KV_BLOCKS"
  fi
  if [ "$CLUSTER" = "CSL" ]; then
    if [ -x /usr/bin/g++-14 ]; then
      pass "g++-14 present (/usr/bin/g++-14)"
    else
      warn "g++-14 not found; relies on precompiled flashinfer-jit-cache + CUTLASS FP4"
    fi
  fi

  echo ""
  echo "--- 3. Scratch Disk & HF Cache Headroom ---"
  mkdir -p "$HF_DIR" 2>/dev/null || true
  if [ -w "$HF_DIR" ]; then
    FREE_GB="$(df -BG "$HF_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
    df -h "$HF_DIR" | awk 'NR<=2 {print "       " $0}'
    if [ "${FREE_GB:-0}" -ge "$MIN_FREE_GB" ]; then
      pass "$HF_DIR writable with ${FREE_GB}G free (>= ${MIN_FREE_GB}G target)"
    else
      warn "$HF_DIR has only ${FREE_GB}G free (< ${MIN_FREE_GB}G target for large weights)"
    fi
  else
    fail "$HF_DIR is not writable"
  fi
  if [ -d "$HF_DIR/hub" ]; then
    du -sh "$HF_DIR"/hub/models--mistralai--* 2>/dev/null || echo "       (no mistralai weights cached yet)"
  fi

  echo ""
  echo "--- 4. Hugging Face Auth, Model Gating & NarrativeQA Check ---"
  python3 - "${MODELS[@]}" <<'PY'
import os, sys
from huggingface_hub import HfApi, get_token

api = HfApi()
tok = get_token() or os.environ.get("HF_TOKEN")
print(f"[{'PASS' if tok else 'WARN'}] HF token present: {bool(tok)}")
rc = 0
for repo in sys.argv[1:]:
    try:
        info = api.model_info(repo, token=tok)
        gated = getattr(info, "gated", False)
        print(f"[PASS] HF access OK: {repo} (gated={gated})")
    except Exception as exc:
        print(f"[FAIL] HF access FAILED for {repo}: {exc}")
        rc = 1
try:
    ds_info = api.dataset_info("deepmind/narrativeqa", token=tok)
    print(f"[PASS] HF dataset reachable: deepmind/narrativeqa (sha={str(ds_info.sha)[:8]})")
except Exception as exc:
    print(f"[WARN] HF dataset check deepmind/narrativeqa: {exc}")
sys.exit(rc)
PY
  if [ $? -ne 0 ]; then
    FAILS=$((FAILS + 1))
  fi

  echo ""
  echo "--- 5. End-to-End Proxy + Benchmark Driver Dry-Run (CPU Mock) ---"
  SMOKE_DIR="/tmp/sc_ready_smoke_${USER}_$$"
  mkdir -p "$SMOKE_DIR"
  if python3 -m benchmarks.bench_proxy     --mock-upstream --mock-embedder     --policies bypass lfu shadowcache     --n-requests 40 --warmup 10 --concurrency 2 --sync-replay     --output-dir "$SMOKE_DIR" >/tmp/sc_smoke_$$.log 2>&1; then
    pass "bench_proxy mock smoke test succeeded (3 policies, 40 reqs)"
  else
    fail "bench_proxy mock smoke test FAILED:"
    tail -n 25 /tmp/sc_smoke_$$.log || true
  fi
  rm -rf "$SMOKE_DIR" /tmp/sc_smoke_$$.log

  echo ""
  echo "--- 6. Git Push Dry-Run & Slurm Queue ---"
  if git push --dry-run origin main >/dev/null 2>&1; then
    pass "git push --dry-run origin main succeeded (EXIT trap auto-sync ready)"
  else
    fail "git push --dry-run origin main FAILED (check SSH key / PAT so Slurm results auto-push)"
  fi
  squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %.24b %.20S %.18R" 2>/dev/null || true

  echo ""
  echo "=== SUMMARY ($CLUSTER / $HOST_SHORT): FAILS=$FAILS WARNS=$WARNS ==="
} 2>&1 | tee "$OUT_FILE"

bash scripts/slurm/git_sync_results.sh "Pre-run readiness check ($CLUSTER / $HOST_SHORT, fails=$FAILS)" "$OUT_FILE" || true
exit "$FAILS"
