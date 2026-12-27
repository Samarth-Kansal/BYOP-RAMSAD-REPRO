#!/usr/bin/env bash
# Run once from a fresh checkout. Leave existing checkouts alone.
set -euo pipefail
cd "$(dirname "$0")/.."
pin=$(cat scripts/upstream.commit)
if [[ -e ../RAMSAD ]]; then
    echo "Existing ../RAMSAD left untouched. Expected commit $pin."
    git -C ../RAMSAD rev-parse HEAD
    exit 1
fi
git init -q ../RAMSAD
cd ../RAMSAD
git remote add origin https://github.com/Hendrix8/RAMSAD.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git fetch --depth=1 --filter=blob:none origin "$pin"
git sparse-checkout set --no-cone '/LICENSE' '/README.md' '/pyproject.toml' '/.gitignore' \
  '/src/' '/scripts/' '/alignment/' '/tests/' '/data/raw/VUS/' '/data/raw/descriptions.csv' \
  '/data/raw/Train/001_*' '/data/raw/Train/003_*' '/data/raw/Test/023_*'
git checkout --detach "$pin"
