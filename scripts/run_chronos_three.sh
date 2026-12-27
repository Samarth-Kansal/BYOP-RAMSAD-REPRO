#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/chronos_three
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
{
    .venv-chronos/bin/python -m pip --no-cache-dir check
    .venv-chronos/bin/python -u scripts/chronos_three.py
} 2>&1 | sed 's|/Users/[^/]*/.*/BYOP-RAMSAD-REPRO/||g' | tee results/chronos_three/run.log
