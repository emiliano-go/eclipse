#!/usr/bin/env bash
# Re-measure every model-facing arm on the checkpoint that is trained on this
# domain.
#
# loom8_v7.pt scores 5.0 nats per byte on wiki prose against 5.56 for a uniform
# distribution, so every arm that asked it to read or to answer measured an
# untrained model. final_ts.pt scores 2.76. The harnesses now take the checkpoint
# as an argument and rebuild the shape the checkpoint carries, so this runs the
# same arms against the model that can actually predict.
#
# Waits for the instruction run and its held-out eval rather than sharing the
# card: two CUDA processes on 8 GB halve each other's throughput.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
CK=${CK:-/data/ornith-byte/runs/final_ts.pt}

while pgrep -f 'runwide[.]py' > /dev/null || pgrep -f 'bench_instruct[.]py' > /dev/null; do
  sleep 15
done
sleep 5

echo "=== qa start $(date -Is) ==="
"$PY" -u bench_qa.py --total 1048576 --facts 32 --ckpt "$CK" \
  --out /tmp/qa_ts_1mb.json > /tmp/qa_ts_1mb.log 2>&1
echo "=== qa done $(date -Is) ==="

echo "=== reason start $(date -Is) ==="
"$PY" -u bench_reason.py --total 1048576 --facts 32 --topk 1,2,3 --ckpt "$CK" \
  --out /tmp/reason_ts.json > /tmp/reason_ts.log 2>&1
echo "=== reason done $(date -Is) ==="

echo "=== bypass start $(date -Is) ==="
"$PY" -u probe_addrbypass.py --total 131072 --facts 8 --ckpt "$CK" \
  --out /tmp/bypass_ts.json > /tmp/bypass_ts.log 2>&1
echo "=== bypass done $(date -Is) ==="

echo "=== multihop start $(date -Is) ==="
"$PY" -u bench_multihop.py --total 1048576 --facts 24 --ckpt "$CK" \
  --out /tmp/multihop_ts.json > /tmp/multihop_ts.log 2>&1
echo "=== multihop done $(date -Is) ==="
