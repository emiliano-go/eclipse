#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
$PY -u attr.py --steps 1200 --seed 0 --skip_done --arms nrem,nremgentle,rem,pcindex,full --out /data/ornith-byte/attribution_seed0.json
$PY -u attr.py --steps 1200 --seed 1 --skip_done --arms plain,pc,index,nrem,nremgentle,rem,pcindex,full --out /data/ornith-byte/attribution_seed1.json
$PY -u shrink3.py --steps 300 --seeds 2
echo GRID_ALL_DONE

