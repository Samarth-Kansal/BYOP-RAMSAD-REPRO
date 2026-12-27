#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../RAMSAD/src"
py=.venv-alignment/bin/python
"$py" -m pytest -q -rs -p no:cacheprovider ../RAMSAD/tests
# Upstream's OOD test expects <repo>/data/splits/id. Use the exact same test and
# scripts in an isolated directory with a link to our own generated data.
staging=$(mktemp -d "$PWD/.cache/ood-test.XXXXXX")
mkdir -p "$staging/tests" "$staging/data/splits"
cp ../RAMSAD/tests/test_build_ood_from_id.py "$staging/tests/"
ln -s "$PWD/../RAMSAD/scripts" "$staging/scripts"
ln -s "$PWD/outputs/reproduction/id" "$staging/data/splits/id"
test -f "$staging/data/splits/id/train_segments.parquet"
echo "Rechecking the skipped test with the generated ID files"
"$py" -m pytest -q -rs -p no:cacheprovider "$staging/tests/test_build_ood_from_id.py"
