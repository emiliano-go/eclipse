#!/bin/bash
# wait for the attribution grid, then train the long-quality run
while pgrep -f run_grid.sh > /dev/null; do sleep 60; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u runlong.py --steps 10000 > runlong.log 2>&1
echo LONG_DONE
