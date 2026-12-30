#!/usr/bin/env bash
# Self-contained env: nothing is installed outside this repo folder, no sudo.
# Usage (from the repo root, inside WSL2): bash scripts/bootstrap_wsl.sh [venv-dir]
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${1:-$HOME/.venvs/invariant}"   # on ext4: importing packages over the /mnt/d bridge took minutes
mkdir -p "$(dirname "$VENV")"
mkdir -p .tmp
export TMPDIR="$PWD/.tmp" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
[ -x "$VENV/bin/python" ] || python3 -m venv --without-pip "$VENV"
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  "$VENV/bin/python" - <<'PY'
import hashlib, json, subprocess, sys, urllib.request
d = json.load(urllib.request.urlopen("https://pypi.org/pypi/pip/json"))
u = next(f for f in d["urls"] if f["filename"].endswith(".whl"))
b = urllib.request.urlopen(u["url"]).read()
assert hashlib.sha256(b).hexdigest() == u["digests"]["sha256"], "pip wheel hash mismatch"
p = ".tmp/" + u["filename"]; open(p, "wb").write(b)
subprocess.check_call([sys.executable, p + "/pip", "install", "--no-index", p])
PY
fi
"$VENV/bin/python" -m pip install -r requirements.txt
"$VENV/bin/python" -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo BOOTSTRAP_OK
