#!/usr/bin/env bash
# Run a command with the project env inside WSL2:  bash w.sh python probes/x.py
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" HF_HOME="$PWD/models/hf" TRITON_CACHE_DIR="$HOME/.triton_invariant" PATH="${INVARIANT_VENV:-$HOME/.venvs/invariant}/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export C_INCLUDE_PATH="$HOME/.invariant_hdr/usr/include/python3.12:$HOME/.invariant_hdr/usr/include"
export CC="$PWD/scripts/zigcc" ZIG_GLOBAL_CACHE_DIR="$HOME/.zig_invariant" ZIG_LOCAL_CACHE_DIR="$HOME/.zig_invariant"
exec "$@"
