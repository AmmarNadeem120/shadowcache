#!/usr/bin/env bash
# Zero-GPU Linux CI verification for semantic-router PR #11026
# (feat/shadowcache-eviction-policy) on Duke CSL login node (compsci-login-*).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

mkdir -p results/preflight
OUT_FILE="results/preflight/pr11026_linux_ci.txt"

SR_REPO_URL="https://github.com/AmmarNadeem120/semantic-router.git"
SR_BRANCH="feat/shadowcache-eviction-policy"
XTMP_ROOT="/usr/project/xtmp/${USER}"
SR_DIR="${XTMP_ROOT}/sr-ci"
GO_DIR="${XTMP_ROOT}/go-linux"

go_is_ge_1_24() {
  local go_bin="$1"
  [ -x "$go_bin" ] || return 1
  local ver major rest minor
  ver="$("$go_bin" version 2>/dev/null | awk '{print $3}' | sed 's/^go//')"
  major="${ver%%.*}"
  rest="${ver#*.}"
  minor="${rest%%.*}"
  major="${major%%[!0-9]*}"
  minor="${minor%%[!0-9]*}"
  [ -n "$major" ] && [ -n "$minor" ] || return 1
  if [ "$major" -gt 1 ] || { [ "$major" -eq 1 ] && [ "$minor" -ge 24 ]; }; then
    return 0
  fi
  return 1
}

ensure_go_1_24() {
  local sys_go=""
  sys_go="$(command -v go || true)"
  if [ -n "$sys_go" ] && go_is_ge_1_24 "$sys_go"; then
    echo "Using system Go: $("$sys_go" version) ($sys_go)"
    return 0
  fi

  if go_is_ge_1_24 "${GO_DIR}/go/bin/go"; then
    export PATH="${GO_DIR}/go/bin:${PATH}"
    echo "Using cached portable Go: $(go version) ($(command -v go))"
    return 0
  fi

  local arch go_arch go_tag tarball url
  arch="$(uname -m)"
  case "$arch" in
    x86_64) go_arch="amd64" ;;
    aarch64|arm64) go_arch="arm64" ;;
    *)
      echo "ERROR: Unsupported Linux architecture for portable Go: ${arch}" >&2
      return 1
      ;;
  esac

  go_tag="${GO_VERSION_TAG:-}"
  if [ -z "$go_tag" ]; then
    go_tag="$(curl -fsSL "https://go.dev/VERSION?m=text" 2>/dev/null | head -n 1 | tr -d '\r\n' || true)"
  fi
  if [ -z "$go_tag" ] || [[ ! "$go_tag" =~ ^go[0-9]+\.[0-9]+ ]]; then
    go_tag="go1.24.4"
  fi

  mkdir -p "$GO_DIR"
  tarball="${go_tag}.linux-${go_arch}.tar.gz"
  url="https://go.dev/dl/${tarball}"
  echo "System Go missing or < 1.24; downloading ${url} into ${GO_DIR}..."
  curl -fsSL "$url" -o "${GO_DIR}/${tarball}"
  rm -rf "${GO_DIR}/go"
  tar -C "$GO_DIR" -xzf "${GO_DIR}/${tarball}"
  rm -f "${GO_DIR}/${tarball}"

  export PATH="${GO_DIR}/go/bin:${PATH}"
  if ! go_is_ge_1_24 "$(command -v go)"; then
    echo "ERROR: Downloaded Go is not >= 1.24: $(go version 2>/dev/null || echo unknown)" >&2
    return 1
  fi
  echo "Installed portable Go: $(go version) ($(command -v go))"
}

set +e
(
  set -euo pipefail

  echo "=== Timestamp & Host ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  hostname
  uname -a

  echo ""
  echo "=== 1. Ensure Go 1.24+ & Scratch Caches ==="
  LOCAL_TMP="/tmp/sc-gotmp-${USER}"
  mkdir -p "${XTMP_ROOT}/gopath" "${XTMP_ROOT}/gocache" "${XTMP_ROOT}/gomodcache" "$LOCAL_TMP"
  export GOPATH="${XTMP_ROOT}/gopath"
  export GOCACHE="${XTMP_ROOT}/gocache"
  export GOMODCACHE="${XTMP_ROOT}/gomodcache"
  export GOTMPDIR="$LOCAL_TMP"
  export TMPDIR="$LOCAL_TMP"
  export CGO_ENABLED=1
  export GOMAXPROCS=4

  ensure_go_1_24
  go env GOVERSION GOOS GOARCH CGO_ENABLED GOPATH GOCACHE GOMODCACHE
  gcc --version 2>/dev/null | head -n 1 || echo "WARNING: gcc not found in PATH (-race requires CGO/gcc)"

  echo ""
  echo "=== 2. Clone / Update semantic-router (${SR_BRANCH}) ==="
  if [ -d "${SR_DIR}/.git" ]; then
    git -C "$SR_DIR" remote set-url origin "$SR_REPO_URL"
    git -C "$SR_DIR" fetch origin "$SR_BRANCH"
    git -C "$SR_DIR" checkout -B "$SR_BRANCH" "origin/${SR_BRANCH}"
    git -C "$SR_DIR" reset --hard "origin/${SR_BRANCH}"
  else
    rm -rf "$SR_DIR"
    git clone --branch "$SR_BRANCH" --single-branch "$SR_REPO_URL" "$SR_DIR"
  fi
  echo "Checked out commit: $(git -C "$SR_DIR" rev-parse --short HEAD) ($(git -C "$SR_DIR" log -1 --format='%ci %s'))"

  if [ -f "${SR_DIR}/go.mod" ]; then
    GO_MOD_DIR="$SR_DIR"
  elif [ -f "${SR_DIR}/src/semantic-router/go.mod" ]; then
    GO_MOD_DIR="${SR_DIR}/src/semantic-router"
  else
    FOUND_MOD="$(find "$SR_DIR" -maxdepth 3 -name go.mod | head -n 1 || true)"
    if [ -z "$FOUND_MOD" ]; then
      echo "ERROR: Could not locate go.mod inside ${SR_DIR}" >&2
      exit 1
    fi
    GO_MOD_DIR="$(dirname "$FOUND_MOD")"
  fi
  echo "Go module directory: ${GO_MOD_DIR}"
  cd "$GO_MOD_DIR"

  FAILURES=0
  run_step() {
    local label="$1"
    shift
    echo ""
    echo "=== ${label} ==="
    echo "+ $*"
    if "$@"; then
      echo "[PASS] ${label}"
    else
      local step_rc=$?
      echo "[FAIL] ${label} (rc=${step_rc})"
      FAILURES=$((FAILURES + 1))
    fi
  }

  run_step "3. go vet (cache, extproc, config, configschema)" \
    go vet -p 2 ./pkg/cache ./pkg/extproc ./pkg/config ./pkg/configschema

  run_step "4. go test -race (ShadowCache unit tests in ./pkg/cache)" \
    go test -p 2 -race -v -run 'TestShadowCache|TestInMemoryCacheShadowCache|TestExtractPrefixKey|TestEvictionPolicySelection' ./pkg/cache

  run_step "5. go test (./pkg/config ./pkg/configschema)" \
    go test -p 2 ./pkg/config ./pkg/configschema

  run_step "6. go test -p 2 -c ./pkg/extproc (compile check)" \
    go test -c ./pkg/extproc
  rm -f "${GO_MOD_DIR}/extproc.test"

  if [ "$FAILURES" -gt 0 ]; then
    echo ""
    echo "CI FAILED: ${FAILURES} step(s) failed." >&2
    exit 1
  fi
  echo ""
  echo "ALL PR #11026 LINUX CI CHECKS PASSED."
) 2>&1 | tee "$OUT_FILE"
CI_RC="${PIPESTATUS[0]}"
set -e

{
  echo ""
  echo "=== Summary ==="
  echo "exit_code=${CI_RC} host=$(hostname) finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee -a "$OUT_FILE"

cd "$REPO_ROOT"
bash scripts/slurm/git_sync_results.sh \
  "PR #11026 Linux CI verification ($(hostname), rc=${CI_RC})" "$OUT_FILE" || true
exit "$CI_RC"
