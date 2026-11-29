"""Does set-associativity fix the residual recall loss? Direct vs k-way buckets.

The fast tournament showed retention policy removes the distance decay, but a
direct-mapped table still loses entries when two different 8-grams hash to the
same slot. With 16,840 distinct keys in 65,536 slots (4x undersubscribed) that
still cost a needle, so the leftover failure is collisions, not capacity.

A k-way set-associative table gives each bucket k slots at the SAME total
memory, and the retention rule decides which way to evict, so policy and
collision resistance compose instead of competing.

Same stream, same needles, same total slots in the equal-memory comparison, so
the only variable is the mapping.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_policy import PolicyIndex, build  # noqa: E402  reuse needles
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


class AssocIndex:
    """k-way set-associative 8-gram table, retention applied per bucket."""

    def __init__(self, size_log2=12, ways=2, policy="rare"):
        self.ways = ways
        self.nbuckets = (1 << size_log2) // ways
        self.policy = policy
        self.nb = torch.zeros(self.nbuckets, ways, dtype=torch.long, device=dev)
        self.fp = torch.full((self.nbuckets, ways), -1, dtype=torch.long, device=dev)
        self.seen = torch.zeros(self.nbuckets, ways, dtype=torch.bool, device=dev)
        self.cnt = torch.zeros(self.nbuckets, ways, dtype=torch.long, device=dev)

    def store(self, keys, next_bytes):
        for k, v in zip(keys.tolist(), next_bytes.tolist()):
            if k < 0:
                continue
            b = k % self.nbuckets
            same = (self.seen[b] & (self.fp[b] == k)).nonzero()
            if same.numel():
                w = int(same[0, 0])
                self.nb[b, w] = v
                self.cnt[b, w] += 1
                continue
            free = (~self.seen[b]).nonzero()
            if free.numel():
                w = int(free[0, 0])
            elif self.policy == "recent":
                w = 0
            else:
                w = int(self.cnt[b].argmax())  # evict the most-repeated incumbent
            self.nb[b, w] = v
            self.fp[b, w] = k
            self.seen[b, w] = True
            self.cnt[b, w] = 1

    def retrieve(self, keys):
        n = keys.shape[0]
        out_nb = torch.zeros(n, dtype=torch.long, device=dev)
        out_hit = torch.zeros(n, dtype=torch.long, device=dev)
        for i, k in enumerate(keys.tolist()):
            if k < 0:
                continue
            b = k % self.nbuckets
            same = (self.seen[b] & (self.fp[b] == k)).nonzero()
            if same.numel():
                w = int(same[0, 0])
                out_nb[i] = self.nb[b, w]
                out_hit[i] = 1
        return out_nb, out_hit.unsqueeze(-1).float()

    def mb(self):
        return round(self.nbuckets * self.ways * 25 / 1e6, 3)


def run_one(stream, queries, recs, model, index, label):
    loop = FastLoop(model, 1, use_graph=True)
    loop.bidx = index
    qmap = {q: k for q, k in queries}
    got = {}
    t0 = time.perf_counter()
    for i, b in enumerate(stream):
        lp = loop.step([int(b)], copy_on=True)
        k = qmap.get(i)
        if k is not None:
            got[k] = lp[0].clone()
    wall = time.perf_counter() - t0
    rows = []
    for k, rec in enumerate(recs):
        lp = got.get(k)
        if lp is None:
            continue
        correct = rec["needle"][8]
        rank = int((lp > lp[correct]).sum().item()) + 1
        rows.append({"want": rec["want"], "rank": rank, "top1": rank == 1})
    by = {}
    for r in rows:
        by.setdefault(r["want"], []).append(r["top1"])
    return {"arm": label, "index_mb": index.mb(),
            "ms_per_byte": round(wall * 1000 / len(stream), 3),
            "top1": round(sum(r["top1"] for r in rows) / max(1, len(rows)), 4),
            "per_distance": {str(d): round(sum(v) / len(v), 3) for d, v in sorted(by.items())}}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=16384)
    ap.add_argument("--distances", default="512,4096,12000")
    ap.add_argument("--per_distance", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stream, queries, recs = build(a.total,
                                 [int(x) for x in a.distances.split(",")],
                                 a.per_distance, a.seed)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    print(json.dumps({"stage": "setup", "bytes": len(stream), "needles": len(recs)}), flush=True)

    arms = [
        ("direct-recent-2^12", PolicyIndex(12, "recent")),
        ("direct-rare-2^12", PolicyIndex(12, "rare")),
        ("assoc2-rare-2^12", AssocIndex(12, 2, "rare")),
        ("assoc4-rare-2^12", AssocIndex(12, 4, "rare")),
    ]
    out = []
    for label, idx in arms:
        r = run_one(stream, queries, recs, model, idx, label)
        out.append(r)
        print(json.dumps({"stage": "arm", **r}), flush=True)

    print(json.dumps({"stage": "assoc_tournament",
                      "ranking": sorted(out, key=lambda r: -r["top1"])}), flush=True)


if __name__ == "__main__":
    main()
