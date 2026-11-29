"""Recall curve: can it retrieve a verbatim 8-gram at distance D?

The copy index is non-parametric: it maps an 8-gram to the next byte, exactly,
and training does not change what it stores. So the question splits cleanly:

  copy OFF -> how far can the parametric model reach? Its local window is about
              192 bytes, so anything past that must fall to chance. This is the
              "worse sliding window" baseline.
  copy ON  -> does the exact index restore retrieval at any distance? If yes,
              this is not a sliding window; it has verbatim long-range recall.

A needle is 16 random printable bytes whose 8-byte prefix occurs exactly once in
the stream. The original occurrence is placed so its prefix ends D bytes before
the query. At the query the same 8 bytes are repeated and the true 9th byte is
scored: probability, rank, and top-1.
"""
import argparse
import json
import math
import random
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"
ALPHA = [b for b in range(33, 127) if b not in (34, 39, 92)]


def background(docs, total):
    # Symbols are fed verbatim: 256 is the EOT the model was trained on, and
    # rewriting it to a space puts the stream off-distribution (model at chance).
    out = []
    i = 0
    while len(out) < total:
        out.extend(int(b)
                   for b in docs[i % len(docs)])
        i += 1
    return out[:total]


def make_needle(rng, bg, taken):
    for _ in range(20000):
        n = bytes(rng.choice(ALPHA) for _ in range(16))
        if n in taken or bg.find(n[:8]) >= 0:
            continue
        taken.add(n)
        return n
    raise RuntimeError("could not build a unique needle")


def score(lp, correct):
    p = math.exp(float(lp[correct]))
    rank = int((lp > lp[correct]).sum().item()) + 1
    return p, rank, int(lp.argmax().item()) == correct


def run_arm(model, stream, queries, copy_on):
    loop = FastLoop(model, 1, use_graph=True)
    qmap = {q: k for q, k in queries}
    got = {}
    for i, b in enumerate(stream):
        lp = loop.step([int(b)], copy_on=copy_on)
        k = qmap.get(i)
        if k is not None:
            got[k] = lp[0].clone()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--total", type=int, default=16384)
    ap.add_argument("--distances", default="128,512,2048,8192")
    ap.add_argument("--arm", default="both", choices=["on", "off", "both"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(8)]
    bg = background(docs, a.total)

    rng = random.Random(a.seed)
    taken = set()
    needles = []
    for D in [int(x) for x in a.distances.split(",")]:
        p = a.total - 16 - D
        if p < 64:
            continue
        n = make_needle(rng, bg, taken)
        bg[p:p + 16] = n
        needles.append({"wanted": D, "pos": p, "needle": n})

    stream = bytearray(bg)
    queries = []
    for k, rec in enumerate(needles):
        stream.extend(rec["needle"][:8])
        qpos = len(stream) - 1
        stream.extend(b" and then the story goes on. ")
        queries.append((qpos, k))

    model = load_model(a.ckpt)
    results = {}
    arms = ["on", "off"] if a.arm == "both" else [a.arm]
    for arm in arms:
        got = run_arm(model, stream, queries, arm == "on")
        rows = []
        for k, rec in enumerate(needles):
            qpos = queries[k][0]
            actual = qpos - (rec["pos"] + 8)
            p, rank, top1 = score(got[k], rec["needle"][8])
            rows.append({"want": rec["wanted"], "actual_dist": actual,
                         "prob": round(p, 6), "rank": rank, "top1": bool(top1)})
        results[arm] = rows
        print(json.dumps({"stage": "arm", "arm": arm, "rows": rows}), flush=True)

    summary = {}
    for arm, rows in results.items():
        by = {}
        for r in rows:
            by.setdefault(r["want"], []).append(r)
        summary[arm] = {
            "top1_rate": round(sum(r["top1"] for r in rows) / max(1, len(rows)), 4),
            "mean_prob": round(sum(r["prob"] for r in rows) / max(1, len(rows)), 6),
            "mean_rank": round(sum(r["rank"] for r in rows) / max(1, len(rows)), 2),
            "per_distance_top1": {str(d): [r["top1"] for r in v] for d, v in by.items()},
        }
    print(json.dumps({"stage": "recall_summary", "total": a.total,
                      "ckpt": a.ckpt, "summary": summary,
                      "reads": "if on holds while off collapses past about 192 bytes, "
                               "this is exact retrieval, not a sliding window"}),
          flush=True)


if __name__ == "__main__":
    main()

