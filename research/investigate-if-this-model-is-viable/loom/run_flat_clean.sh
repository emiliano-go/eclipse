#!/bin/bash
# Wait for every heavy job to finish, then re-measure 1M context alone.
# The 262K mark of the first run already shows grid pressure (3.63 vs 3.47),
# so the last two marks cannot separate memory growth from contention.
while pgrep -f 'runlong[.]py' > /dev/null || pgrep -f 'attr[.]py' > /dev/null || pgrep -f 'sleepx_cycles[.]py' > /dev/null; do sleep 60; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_flat.py --total 1048576 --window 2048 --marks 4096,65536,262144,1048576 > bench_flat_clean.log 2>&1
