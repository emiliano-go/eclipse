#!/bin/bash
# The decode handoff at the lengths that matter, with and without the serving
# bank cap, so the two effects stay separated instead of averaged together.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom || exit 1
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python

run () { echo "=== $* $(date -Is)"; $PY -u check_decode.py "$@"; }

run --bytes 1048576 --tile 1024 --window 1024 --ref windowed --bank_cap 1024
run --bytes 1048576 --tile 1024 --window 1024 --ref windowed
run --bytes 4194304 --tile 2048 --window 2048 --ref windowed --bank_cap 2048
run --bytes 4194304 --tile 2048 --window 2048 --ref windowed
echo "=== done $(date -Is)"
