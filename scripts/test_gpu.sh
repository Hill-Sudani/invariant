# GPU tests, one file after another: together they would not fit in 4 GB. Fails if any file fails.
export TMPDIR=/tmp; rc=0
for t in lora_gpu engine_gpu exact_gpu; do python -m pytest -q -p no:cacheprovider tests/test_$t.py 2>&1 | grep -E 'passed|failed|rror'; [ "${PIPESTATUS[0]}" = 0 ] || rc=1; done
echo "gpu tests rc=$rc"; exit $rc
