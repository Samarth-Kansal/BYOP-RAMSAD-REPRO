#!/bin/bash
# Recompute the compact reports from the offline logs, checkpoints and selection files.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv-alignment/bin/python
mkdir -p results/reproduction
"$py" -u scripts/summarize_benchmark.py
"$py" -u scripts/check_scores.py
"$py" -u scripts/trace_023.py
"$py" -u scripts/audit_inputs.py > results/reproduction/input_audit.log
"$py" -u scripts/check_width.py chronos id fixed ood
"$py" -u scripts/check_width.py alignment id fixed ood
"$py" -u scripts/coverage_study.py id fixed
"$py" -u scripts/ensemble_plan.py id fixed ood
"$py" -u scripts/plot_benchmark.py
"$py" -u scripts/capture_logs.py
echo "Reports saved in results/reproduction"
