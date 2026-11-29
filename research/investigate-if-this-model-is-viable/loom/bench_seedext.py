"""Does match LENGTH fix the precision problem, and what is a far hit worth then?

The copy gate currently sees one number: hit or no hit. An 8-byte cue that
extends 5 bytes is almost certainly coincidence; one that extends 60 bytes is a
real repeat. String attractors and minimizer sketching both say the same thing
from the compression side: repetition lives in long phrases, not in fixed-length
shingles.

One forward pass with copy disabled gives the base distribution; every mixture is
then closed form, so the whole question costs one GPU run. The per-bucket gate
weight is fitted on the first half of the stream and scored on the second.
"""
import json
import math
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402


def _lae(a, b):
    """log(exp(a) + exp(b)), stable. Python's math module has no logaddexp."""
    m = a if a > b else b
    if m == -float("inf"):
        return m
    return m + math.log1p(math.exp(-abs(a - b)))



W = 8
FAR = 4096
TOTAL = 65536
EDGES = [0, 16, 32, 64, 128, 10**9]


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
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


def label_of(L):
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if lo <= L < hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    return "?"


def harvest(s):
    """For every far hit: extension length, stored next byte, and position."""
    last = {}
    out = []
    for p in range(W - 1, len(s) - 1):
        cue = tuple(s[p - W + 1:p + 1])
        q = last.get(cue)
        if q is not None and p - q >= FAR:
            f = 0
            while p + f < len(s) and q + f < len(s) and s[q + f] == s[p + f]:
                f += 1
            b = 0
            while p - 1 - b >= 0 and q - 1 - b >= 0 and s[q - 1 - b] == s[p - 1 - b]:
                b += 1
            out.append((p, f + b, s[q + 1], s[p + 1]))
        last[cue] = p
    return out


def main():
    doc = longest_document()
    s = doc[:TOTAL]
    hits = harvest(s)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    loop = FastLoop(model, 1, use_graph=True)

    # one copy-free pass; keep only the two log-probs each hit needs
    want = {}
    for p, L, stored, target in hits:
        want[p] = (L, stored, target)
    rows = []
    for i in range(len(s) - 1):
        lp = loop.step([int(s[i])], copy_on=False)
        rec = want.get(i)
        if rec is not None:
            L, stored, target = rec
            rows.append((L, float(lp[0, stored]), float(lp[0, target]), stored == target))
    print(json.dumps({"stage": "setup", "doc_len": len(doc), "stream": len(s),
                      "far_hits": len(rows)}), flush=True)

    # per-bucket agreement and base CE
    buckets = {}
    for L, lp_st, lp_t, agree in rows:
        buckets.setdefault(label_of(L), []).append((lp_st, lp_t, agree))
    summary = {}
    for k, v in buckets.items():
        summary[k] = {
            "n": len(v),
            "share": round(len(v) / len(rows), 3),
            "agreement": round(sum(1 for x in v if x[2]) / len(v), 3),
            "ce_base": round(-sum(x[1] for x in v) / len(v), 4),
        }
    print(json.dumps({"stage": "buckets", "rows": summary}), flush=True)

    # fit one gate weight per bucket on the first half, score on the second
    half = len(rows) // 2
    fit, test = rows[:half], rows[half:]

    def mix_ce(group, g):
        total = 0.0
        for L, lp_st, lp_t, agree in group:
            if agree:
                total += -_lae(math.log1p(-g) + lp_t, math.log(g))
            else:
                total += -(math.log1p(-g) + lp_t)
        return total / max(1, len(group))

    grid = [i / 20 for i in range(1, 20)]
    out = {}
    for k in buckets:
        fit_k = [r for r in fit if label_of(r[0]) == k]
        test_k = [r for r in test if label_of(r[0]) == k]
        if not fit_k or not test_k:
            continue
        best_g = min(grid, key=lambda g: mix_ce(fit_k, g))
        base = -sum(r[2] for r in test_k) / len(test_k)
        tuned = mix_ce(test_k, best_g)
        out[k] = {"n_test": len(test_k), "g_fit": round(best_g, 2),
                  "ce_base": round(base, 4), "ce_gated": round(tuned, 4),
                  "gain": round(base - tuned, 4)}
    print(json.dumps({"stage": "gated", "rows": out}), flush=True)

    # what the whole far band is worth with per-bucket gating
    gainsum = 0.0
    for k, v in out.items():
        gainsum += (v["ce_base"] - v["ce_gated"]) * v["n_test"]
    overall = gainsum / max(1, sum(v["n_test"] for v in out.values()))
    print(json.dumps({"stage": "seedext", "far_hits": len(rows),
                      "share_of_stream": round(len(rows) / len(s), 4),
                      "gated_far_gain": round(overall, 4),
                      "contribution": round(overall * len(rows) / len(s), 5),
                      "reads": "length is a free precision signal; if agreement "
                               "rises with length, seed-and-extend beats the fixed gate"}),
          flush=True)


if __name__ == "__main__":
    main()
