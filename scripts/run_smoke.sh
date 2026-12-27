#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/smoke
export PYTHONDONTWRITEBYTECODE=1
export TQDM_DISABLE=1
{
  .venv/bin/python -m pip --no-cache-dir check
  .venv/bin/python -u scripts/smoke.py
  PYTHONPATH=../RAMSAD/src .venv/bin/python -m pytest -p no:cacheprovider -q ../RAMSAD/tests/test_ensemble.py
} 2>&1 | sed -E 's|/private/var/folders/[^ ]*/tmp[^ /]+|<tmp>|g; s|/var/folders/[^ ]*/tmp[^ /]+|<tmp>|g; s|/Users/.*/results/smoke/|results/smoke/|g' | tee results/smoke/run.log
