#!/bin/bash
# wait for the 1M-context benchmark to finish so its last marks stay uncontended
while pgrep -f 'bench_flat[.]py' > /dev/null; do sleep 30; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u sleepx_cycles.py --blocks 4 --steps 1200 --val_docs 32 --arms control,interleaved,once > sleepx_cycles.log 2>&1
