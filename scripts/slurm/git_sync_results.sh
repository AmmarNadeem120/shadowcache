#!/usr/bin/env bash
# Commit and push cluster results/logs under results/ back to origin/main
# so results can be pulled directly without manual copy/paste.
set -euo pipefail

COMMIT_MSG="${1:-Add cluster results snapshot}"
shift || true
TARGET_PATHS=("$@" )
if [ "${#TARGET_PATHS[@]}" -eq 0 ]; then
  TARGET_PATHS=("results")
fi

# Ensure git identity exists on fresh cluster clones
if ! git config user.name >/dev/null 2>&1; then
  git config --local user.name "Ammar"
fi
if ! git config user.email >/dev/null 2>&1; then
  git config --local user.email "AmmarNadeem670@gmail.com"
fi

git add -- "${TARGET_PATHS[@]}" 2>/dev/null || true

if git diff --cached --quiet; then
  echo "[git_sync_results] No new changes under ${TARGET_PATHS[*]} to commit."
  exit 0
fi

git commit -m "$COMMIT_MSG"

# Retry rebase + push in case parallel Slurm jobs finish simultaneously
for attempt in 1 2 3 4; do
  git pull --rebase --autostash origin main || true
  if git push origin main; then
    echo "[git_sync_results] Pushed '${COMMIT_MSG}' to origin/main."
    exit 0
  fi
  echo "[git_sync_results] Push attempt ${attempt} failed; retrying in 5s..." >&2
  sleep 5
done

echo "[git_sync_results] WARNING: Could not push to origin/main (check git auth/SSH/PAT on cluster)." >&2
exit 0
