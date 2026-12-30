#!/usr/bin/env bash
# Python.h for Triton's driver build, without root: download Ubuntu's signed package, unpack it, install nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tmp/deb && cd .tmp/deb
# Release-pocket version: point releases get deleted from the mirror, this one does not. Headers are ABI-stable in 3.12.
apt-get download libpython3.12-dev=3.12.3-1
mkdir -p "$HOME/.invariant_hdr"
dpkg-deb -x libpython3.12-dev_*.deb "$HOME/.invariant_hdr"
ls "$HOME/.invariant_hdr/usr/include/python3.12/Python.h"
