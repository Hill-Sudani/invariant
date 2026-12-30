#!/usr/bin/env bash
# Runs the test files that need no GPU side by side. Usage: bash w.sh bash scripts/test_cpu.sh
export TMPDIR=/tmp
out=$(mktemp -d); pids=(); names=(); rc=0
for t in test_scheduler test_server test_kv test_pool test_paging_model test_stats; do
  python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$out/$t" 2>&1 &
  pids+=($!); names+=("$t")
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; r=$?
  [ $r -eq 0 ] || rc=1
  echo "== ${names[$i]} exit $r"; tail -n 5 "$out/${names[$i]}"
done
rm -r "$out"
echo "rc=$rc"; exit $rc
