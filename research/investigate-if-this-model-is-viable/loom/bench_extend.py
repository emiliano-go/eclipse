"""After an exact 8-byte cue hits at long distance, how far does the match run?

This decides whether seed-and-extend (BLAST / minimap2 style) is worth building.
An 8-byte hit that extends to 200 bytes hands the model a real paragraph of
earlier text; a hit that extends to 10 bytes is no better than the single-byte
copy we already have. Reported for both a bag of files and one long document,
because the two have different repetition structures.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.shards import TargetDataset  # noqa: E402

W = 8
FAR = 4096


def rows():
    return TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)


def bag(total):
    va = rows()
    out = []
    i = 0
    while len(out) < total:
        out.extend(int(b) for b in torch.as_tensor(va[i % len(va)][0]).tolist())
        i += 1
    return out[:total]


def longest_document():
    va = rows()
    runs, cur = [], []
    for i in range(len(va)):
        row = [int(b) for b in torch.as_tensor(va[i][0]).tolist()]
        cur.extend(row)
        if any(b == 257 for b in row[1:]):
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def stats(s, label):
    last = {}
    fwd = []
    bwd = []
    for p in range(W - 1, len(s) - 1):
        cue = tuple(s[p - W + 1:p + 1])
        q = last.get(cue)
        if q is not None and p - q >= FAR:
            f = 0
            while (p + f < len(s) and q + f < len(s) and s[q + f] == s[p + f]):
                f += 1
            b = 0
            while p - 1 - b >= 0 and q - 1 - b >= 0 and s[q - 1 - b] == s[p - 1 - b]:
                b += 1
            fwd.append(f)
            bwd.append(b)
        last[cue] = p
    if not fwd:
        return {"stage": label, "n": 0}
    fwd.sort()
    pick = lambda a: fwd[int(a * (len(fwd) - 1))]
    return {
        "stage": label,
        "n": len(fwd),
        "median_fwd": pick(0.5),
        "p90_fwd": pick(0.9),
        "p99_fwd": pick(0.99),
        "max_fwd": fwd[-1],
        "share_ge_64": round(sum(1 for x in fwd if x >= 64) / len(fwd), 3),
        "share_ge_128": round(sum(1 for x in fwd if x >= 128) / len(fwd), 3),
        "share_ge_256": round(sum(1 for x in fwd if x >= 256) / len(fwd), 3),
        "share_span_ge_256": round(
            sum(1 for f, b in zip(fwd, bwd) if f + b >= 256) / len(fwd), 3),
        "median_back": sorted(bwd)[len(bwd) // 2],
    }


b = bag(49152)
d = longest_document()
print(json.dumps(stats(b, "bag-of-files")), flush=True)
print(json.dumps(stats(d, "single-document")), flush=True)
