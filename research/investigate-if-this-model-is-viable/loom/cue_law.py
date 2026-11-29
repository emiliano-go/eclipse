"""The optimal copy-gate weight has a closed form, and its only unknown is measurable.

Mixing the base distribution with a stored next byte is

    p = (1 - g) * p_base + g * delta(stored)

and the optimal g for cross-entropy is textbook Bayes interpolation (the same
formula as Katz backoff / kNN-LM's adaptive lambda):

    g* = max(0, (a - p_b) / (1 - p_b))

where a = P(the stored byte is actually the right one | the cue's features) and
p_b = p_base(stored). Everything the gate needs is therefore a single number a,
and a is an empirical frequency that can be measured offline on real prose in
seconds -- no forward pass, no training.

That matters because our gate never receives a: copyfix2.py builds its input as
[base_logprobs(260), stored_byte_emb(128), hit(1)]. So it cannot condition on
the quantity the formula says the decision is a function of.

This script measures a, split by the three features the gate is missing and by
one more that costs nothing: whether the cue's previous continuations AGREED.
Last-write-wins throws that away, but if consistency separates reliable hits
from unreliable ones, it is a free reliability bit.

Output: P(agree) and the implied g* per cell, plus coverage.
"""
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")


def prose(total):
    import torch
    from byte_agent.shards import TargetDataset
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    out = []
    i = 0
    while len(out) < total:
        row = torch.as_tensor(va[i % len(va)][0]).tolist()
        out.extend(int(b) for b in row)
        i += 1
    return out[:total]


def analyse(s, width):
    """P(next byte agrees with the stored one), bucketed by the features we lack."""
    last = {}
    cells = {}
    total = 0
    hits = 0
    for p in range(width - 1, len(s) - 1):
        key = tuple(s[p - width + 1:p + 1])
        nxt = s[p + 1]
        rec = last.get(key)
        if rec is None:
            last[key] = {"pos": p, "last": nxt, "prev": None, "count": 0}
            continue
        d = p - rec["pos"]
        dist_b = 0 if d < 1024 else (1 if d < 4096 else 2)
        cnt_b = 0 if rec["count"] == 0 else (1 if rec["count"] == 1 else 2)
        cons = 1 if (rec["count"] >= 1 and rec["prev"] is not None
                     and rec["prev"] == rec["last"]) else 0
        agree = 1 if rec["last"] == nxt else 0
        total += 1
        hits += 1
        c = cells.setdefault((dist_b, cnt_b, cons), [0, 0])
        c[0] += 1
        c[1] += agree
        rec["prev"] = rec["last"]
        rec["last"] = nxt
        rec["pos"] = p
        rec["count"] += 1

    rows = []
    for (dist_b, cnt_b, cons), (n, ag) in sorted(cells.items()):
        a = ag / n
        rows.append({
            "dist": ["<1K", "1K-4K", ">=4K"][dist_b],
            "repeats": ["1st", "2nd", "3rd+"][cnt_b],
            "consistent": bool(cons),
            "n": n,
            "share": round(n / max(1, total), 4),
            "a": round(a, 4),
        })
    return rows, total


def gstar(a, p_b):
    return max(0.0, (a - p_b) / (1.0 - p_b)) if a > p_b else 0.0


def summarise(rows, label):
    far = [r for r in rows if r["dist"] == ">=4K"]
    def agg(rs):
        n = sum(r["n"] for r in rs)
        if not n:
            return None
        a = sum(r["a"] * r["n"] for r in rs) / n
        return {"n": n, "a": round(a, 4),
                "g*_at_pb0.05": round(gstar(a, 0.05), 3),
                "g*_at_pb0.20": round(gstar(a, 0.20), 3)}
    cons = [r for r in far if r["consistent"]]
    incons = [r for r in far if not r["consistent"]]
    return {
        "cue_width": label,
        "far_all": agg(far),
        "far_consistent": agg(cons),
        "far_inconsistent": agg(incons),
    }


def main():
    s = prose(65536)
    out = {"stage": "cue_law", "bytes": len(s)}
    rows8, tot8 = analyse(s, 8)
    rows16, tot16 = analyse(s, 16)
    print(json.dumps({"stage": "cells8", "rows": rows8}), flush=True)
    print(json.dumps({"stage": "cells16", "rows": rows16}), flush=True)
    out["width8"] = summarise(rows8, 8)
    out["width16"] = summarise(rows16, 16)

    best = None
    for r in rows8:
        if r["dist"] == ">=4K" and r["n"] > 200:
            if best is None or r["a"] > best["a"]:
                best = dict(r)
    out["best_far_cell"] = best
    out["reads"] = ("g* = max(0, (a - p_b)/(1 - p_b)) needs only a, and a is an "
                    "offline frequency. If consistent and inconsistent cells "
                    "separate, the gate should be given the consistency bit.")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
