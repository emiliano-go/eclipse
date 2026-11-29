#!/bin/bash
# wait for the pack reconciliation, then take the whole GPU for one clean 1 MB pass
while pgrep -f 'bench_pack[.]py' > /dev/null; do sleep 15; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_1m.py > one_mb.log 2>&1
