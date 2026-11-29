#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_flat.py --total 1048576 --window 2048 --marks 4096,16384,65536,262144,524288,1048576 > bench_flat.log 2>&1
echo FLAT_DONE
