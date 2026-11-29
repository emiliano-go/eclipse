#!/bin/bash
# Waits for the running 256 KiB state check, then runs the two things that
# depend on state parity, in order. One GPU, so they queue rather than share.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom || exit 1
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python

while pgrep -f 'check_state[.]py' > /dev/null; do sleep 5; done

for n in 8192 65536 262144; do
  echo "=== decode ${n} $(date -Is)"
  $PY -u check_decode.py --bytes $n --window 1024
done

for s in 0 1; do
  echo "=== capacity 4MiB train seed ${s} $(date -Is)"
  $PY -u bench_recall_long.py --data /data/ornith-byte/targets/train-full \
      --lengths 4194304 --bits 16,20,22 --reps 8 --seed $s
done
echo "=== done $(date -Is)"
