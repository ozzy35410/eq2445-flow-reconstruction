#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f EXPORT_MANIFEST.json ]]; then
  echo 'Run this script from a clean export created by scripts.export_repository.' >&2
  exit 1
fi
command -v gh >/dev/null || { echo 'GitHub CLI (gh) is required.' >&2; exit 1; }
gh auth status
# Avoid creating __pycache__ in the source snapshot before its integrity check.
PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.export_repository --verify .
if [[ ! -d .git ]]; then
  git init
  git symbolic-ref HEAD refs/heads/main
fi
if git remote get-url origin >/dev/null 2>&1; then
  echo 'origin already exists. Inspect it; this script will not replace or force-push it.' >&2
  exit 1
fi
if ! git config --get user.name >/dev/null; then
  git config user.name "$(gh api user --jq '.name // .login')"
fi
if ! git config --get user.email >/dev/null; then
  eq2445_login="$(gh api user --jq '.login')"
  eq2445_id="$(gh api user --jq '.id')"
  git config user.email "${eq2445_id}+${eq2445_login}@users.noreply.github.com"
fi
git add -- .
if ! git diff --cached --quiet; then
  git commit -m "Add reproducible conditional flow matching baseline"
fi
gh repo create "${1:-eq2445-flow-reconstruction}" --private --source=. --remote=origin --push \
  --description 'EQ2445 image reconstruction with conditional flow matching, PSNR and DISTS'
gh repo view --json url --jq .url
