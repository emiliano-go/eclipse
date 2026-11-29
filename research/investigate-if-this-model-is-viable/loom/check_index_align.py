"""Assert that the index's stored byte is aligned with the byte it predicts.

The first build of the cue table reversed the cue array and the value array,
which are one element apart in length, so every cue was paired with the value of
the cue before it and the table stored each cue's own last byte. That made the
stored byte agree with the target on all hits, which looked like a spectacular
result and was an off-by-one. This is the check that catches it: the correct
alignment has to beat its neighbours by a wide margin, and a table that is
shifted by one gives close to chance.

Exits non-zero if the alignment is wrong, so a future change to the folding or
the reversal cannot quietly reintroduce the bug.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_mixindex import build_index, lookup  # noqa: E402
from textshards import PlainDataset  # noqa: E402

W = 8
TRAIN = "/data/ornith-byte/text/tinystories_v2_train.txt"
VAL = "/data/ornith-byte/plain/val-ts"

idx = build_index(TRAIN, W, 8.0)
ds = PlainDataset(VAL, seq_len=1024)
acc = {}
for wi in range(0, 200, 20):
    sym = np.asarray(ds[wi][0])
    stored, _hit, _cnt = lookup(idx, sym, W)
    tgt = sym[1:]
    for shift in (0, 1, -1):
        if shift == 0:
            pred = stored[: len(tgt)]
        elif shift == 1:
            pred = stored[1:]
        else:
            pred = np.concatenate([[stored[0]], stored[: len(tgt) - 1]])
        m = pred >= 0
        a = acc.setdefault(shift, [0, 0])
        a[0] += int((m & (pred == tgt)).sum())
        a[1] += int(m.sum())

for shift in sorted(acc):
    ok, n = acc[shift]
    print("shift %+d: %6d hits, stored byte correct on %.4f" % (shift, n, ok / max(1, n)))

right = acc[0][0] / max(1, acc[0][1])
neighbours = max(acc[-1][0] / max(1, acc[-1][1]), acc[1][0] / max(1, acc[1][1]))
if right < 0.4 or right < 4 * max(neighbours, 0.05):
    print("FAIL: alignment looks wrong (correct %.4f, best neighbour %.4f)"
          % (right, neighbours))
    raise SystemExit(1)
print("ok: alignment is right and beats the shifted versions %.4f against %.4f"
      % (right, neighbours))
