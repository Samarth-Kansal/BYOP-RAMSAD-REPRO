#!/bin/bash
# Use --wait-for-prep if prepare_benchmark.py id is already in progress.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv-alignment/bin/python
base=outputs/reproduction
mkdir -p "$base"
if [[ ${1:-} != --wait-for-prep ]]; then
  : > "$base/prepare_id.log"
  "$py" -u scripts/prepare_benchmark.py id > "$base/prepare_id.log" 2>&1 &
  prep=$!
fi
wait_for_log() {
  for ((i=0; i<1080; i++)); do
    if grep -q "$1" "$base/prepare_id.log"; then return; fi
    if grep -q 'Traceback' "$base/prepare_id.log"; then return 1; fi
    if [[ -n ${prep:-} ]] && ! kill -0 "$prep" 2>/dev/null; then
      wait "$prep" || return 1
      unset prep
      grep -q "$1" "$base/prepare_id.log"
      return
    fi
    sleep 5
  done
  echo "Timed out waiting for $1"
  return 1
}
wait_for_log '^train (3264, 768)'
"$py" -u scripts/run_alignment.py describe id --part train > "$base/id/text.log" 2>&1
"$py" -u scripts/run_alignment.py train id
wait_for_log '^DONE id'
if [[ -n ${prep:-} ]]; then wait "$prep"; fi
"$py" -u scripts/run_alignment.py describe id --part test >> "$base/id/text.log" 2>&1
"$py" -u scripts/evaluate_benchmark.py id > "$base/id/eval.log" 2>&1
"$py" -u scripts/run_alignment.py ood > "$base/ood.log" 2>&1
"$py" -u scripts/fixed_ood.py > "$base/fixed.log" 2>&1
for variant in fixed ood; do
  "$py" -u scripts/evaluate_benchmark.py "$variant" chronos > "$base/$variant/plain.log" 2>&1
done
for variant in fixed ood; do
  "$py" -u scripts/run_alignment.py train "$variant"
  "$py" -u scripts/evaluate_benchmark.py "$variant" alignment > "$base/$variant/aligned.log" 2>&1
done
