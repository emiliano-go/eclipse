#!/bin/bash
# Serialize behind the flatness bench and the recall baseline: the tournament is
# the comparison that decides whether retention policy beats table size.
while pgrep -f 'bench_flat_rep[.]py' > /dev/null; do sleep 20; done
while pgrep -f 'bench_recall[.]py' > /dev/null; do sleep 20; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_policy.py \
  --total 262144 --distances 512,4096,16384,65536,131072 --per_distance 6 \
  > policy_tournament.log 2>&1
echo POLICY_DONE
