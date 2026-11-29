#!/bin/bash
# Instruction tuning after the document run, then the held-out instruction eval.
#
# The stage-2 recipe this reuses warms the rate back to 8e-5 and decays it,
# because 2403.08763 found that both re-warming and re-decaying beat continuing
# from the previous stage's minimum. The corpus is 95% TinyStoriesInstruct with
# 5% of the stage-1 prose replayed by bytes, the fraction that same paper
# measured as sufficient to stop the earlier distribution being erased.
#
# Waits for the document benchmark rather than sharing the card: two CUDA
# processes on 8 GB halve each other's throughput and make both timings
# meaningless.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
SFT_MIN=${SFT_MIN:-25}
BATCH=${BATCH:-16}
ACCUM=${ACCUM:-2}
OUT=${OUT:-/data/ornith-byte/runs/sft25.pt}

while pgrep -f 'bench_qa[.]py' > /dev/null; do sleep 15; done
sleep 5

# Retrieval inside the reasoning loop, which is the question the document run
# opens: whether a question phrased differently from the answering sentence can
# be served by rewriting the query rather than widening the key.
echo "=== reason start $(date -Is) ==="
"$PY" -u bench_reason.py --total 1048576 --facts 32 --topk 1,2,3 \
  --out /tmp/reason1mb.json > /tmp/reason1mb.log 2>&1
echo "=== reason done $(date -Is) ==="

# Addressing bypass: force the summary stored for the tile that holds a planted
# fact into the read path. If the digits still do not come out, the value format
# is the defect rather than the query.
echo "=== bypass start $(date -Is) ==="
"$PY" -u probe_addrbypass.py --total 98304 --facts 6 \
  --out /tmp/bypass.json > /tmp/bypass.log 2>&1
echo "=== bypass done $(date -Is) ==="

echo "=== sft start $(date -Is) ==="
"$PY" -u runwide.py --minutes "$SFT_MIN" --arm lean --d 256 --layers 8 --tile 1024 \
  --batch "$BATCH" --accum "$ACCUM" --repeat_frac 0 --lr 8e-5 --warmup 120 \
  --eval_every 500 --init /data/ornith-byte/runs/final_ts.pt \
  --train_dir /data/ornith-byte/plain/tsi-mix \
  --val_dir /data/ornith-byte/plain/tsi-val \
  --out "$OUT" \
  --log /data/ornith-byte/runs/sft25.jsonl
echo "=== sft done $(date -Is) ==="

"$PY" -u bench_instruct.py --ckpt /data/ornith-byte/runs/final_ts.pt "$OUT" \
  --n 24 --bytes 320 --show 2
echo "=== instruct eval done $(date -Is) ==="
