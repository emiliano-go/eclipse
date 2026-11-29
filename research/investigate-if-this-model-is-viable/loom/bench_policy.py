"""What should a bounded index RETAIN? A retention tournament.

The index (copyfix2.ByteIndex) is a direct-mapped cache: slot = key % size, and
store() is last-write-wins. With 2^16 slots and about 10^6 distinct 8-grams in a
1 MB document, a unique n-gram (a name, an ID, a figure) is overwritten by the
next colliding common one, so long-range verbatim recall decays to nothing.

arXiv 2611.33625 (State Space Attention) argues that what a bounded model keeps
should be chosen rather than fixed to "keep the most recent", and that a
fixed-context transformer is the special case that always keeps recency. This
tests that thesis on our index, where it is free: the index is non-parametric,
so retention is a pure inference-time change that needs no training at all.

Policies, same table size unless noted:
  recent  last-write-wins (current behaviour, the baseline to beat)
  first   never evict an occupied slot (first writer wins)
  rare    evict only repeats, protect one-off entries (the interesting one)
  big     last-write-wins with 2^20 slots (16x the memory)

Prediction, registered before running: recent collapses past about 65 KB; first
keeps whatever landed early and loses late needles; rare keeps one-off needles at
every distance; big does about as well as rare while costing 16x more memory.
"""
import argparse
import json
import math
import random
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"
ALPHA = [b for b in range(33, 127) if b not in (34, 39, 92)]


class PolicyIndex:
    """8-gram -> next byte with an explicit retention policy on collision."""

    def __init__(self, size_log2=16, policy="recent"):
        self.size = 1 << size_log2
        # "big" is recent-retention with a larger table, not a distinct rule
        self.policy = "recent" if policy == "big" else policy
        self.nb = torch.zeros(self.size, dtype=torch.long, device=dev)
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=dev)
        self.seen = torch.zeros(self.size, dtype=torch.bool, device=dev)
        self.cnt = torch.zeros(self.size, dtype=torch.long, device=dev)

    def store(self, keys, next_bytes):
        idx = keys % self.size
        order = torch.argsort(idx, stable=True)
        idx_s = idx[order]
        keep = torch.ones_like(idx_s, dtype=torch.bool)
        keep[:-1] = idx_s[:-1] != idx_s[1:]
        f = idx_s[keep]
        nbv = next_bytes[order][keep]
        kv = keys[order][keep]

        occupied = self.seen[f]
        same = occupied & (self.fp[f] == kv)
        incumbent = self.cnt[f]

        if self.policy == "recent":
            take = torch.ones_like(occupied)
        elif self.policy == "first":
            take = ~occupied
        elif self.policy == "rare":
            take = (~occupied) | same | (incumbent > 1)
        else:
            raise ValueError(self.policy)

        fresh = take & (~same)
        self.nb[f] = torch.where(take, nbv, self.nb[f])
        self.fp[f] = torch.where(take, kv, self.fp[f])
        self.cnt[f] = torch.where(fresh, torch.ones_like(incumbent),
                                 incumbent + same.long())
        self.seen[f] = self.seen[f] | take

    def retrieve(self, keys):
        idx = keys % self.size
        hit = self.seen[idx] & (self.fp[idx] == keys)
        return self.nb[idx], hit.float().unsqueeze(-1)

    def mb(self):
        n = self.size
        return round((n * 8 + n * 8 + n + n * 8) / 1e6, 2)


def background(docs, total):
    out = []
    i = 0
    while len(out) < total:
        out.extend(int(b)
                   for b in docs[i % len(docs)])
        i += 1
    return out[:total]


def make_needle(rng, bg, taken):
    for _ in range(40000):
        n = bytes(rng.choice(ALPHA) for _ in range(16))
        if n in taken or bg.find(n[:8]) >= 0:
            continue
        taken.add(n)
        return n
    raise RuntimeError("no unique needle")


def build(total, distances, per_distance, seed):
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(8)]
    bg = background(docs, total)
    # A bytes view for the one thing that needs bytes: the needle collision
    # check uses .find(). EOT maps to a space here, which is harmless because
    # needles are printable ASCII and space is excluded from them -- and the
    # model never sees this string, only the verbatim list below.
    bg_text = bytes(32 if b >= 256 else b for b in bg)
    rng = random.Random(seed)
    taken = set()
    recs = []
    for dist in distances:
        for j in range(per_distance):
            p = total - 32 - dist - j * 96
            if p < 64:
                continue
            n = make_needle(rng, bg_text, taken)
            bg[p:p + 16] = n
            recs.append({"want": dist, "pos": p, "needle": n})
    stream = list(bg)   # 256 is a valid id, so a bytearray cannot hold it
    queries = []
    for k, rec in enumerate(recs):
        stream.extend(rec["needle"][:8])
        queries.append((len(stream) - 1, k))
        stream.extend(b" and then the story moves on. ")
    return stream, queries, recs


def run(stream, queries, recs, model, policy, size_log2):
    loop = FastLoop(model, 1, use_graph=True)
    loop.bidx = PolicyIndex(size_log2, policy)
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
        rows.append({"want": rec["want"],
                     "dist": queries[k][0] - (rec["pos"] + 8),
                     "prob": round(math.exp(float(lp[correct])), 5),
                     "rank": rank, "top1": rank == 1})
    by = {}
    for r in rows:
        by.setdefault(r["want"], []).append(r["top1"])
    return {"policy": policy, "slots_log2": size_log2,
            "index_mb": PolicyIndex(size_log2, policy).mb(),
            "ms_per_byte": round(wall * 1000 / len(stream), 3),
            "top1_overall": round(sum(r["top1"] for r in rows) / max(1, len(rows)), 4),
            "per_distance": {str(d): round(sum(v) / len(v), 3)
                             for d, v in sorted(by.items())},
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--total", type=int, default=262144)
    ap.add_argument("--distances", default="512,4096,16384,65536,131072")
    ap.add_argument("--per_distance", type=int, default=6)
    ap.add_argument("--policies", default="recent,first,rare,big")
    ap.add_argument("--slots_log2", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stream, queries, recs = build(a.total,
                                 [int(x) for x in a.distances.split(",")],
                                 a.per_distance, a.seed)
    model = load_model(a.ckpt)
    print(json.dumps({"stage": "setup", "total": a.total, "needles": len(recs),
                      "stream_bytes": len(stream)}), flush=True)

    out = []
    for pol in a.policies.split(","):
        size_log2 = a.slots_log2 + 4 if pol == "big" else a.slots_log2
        r = run(stream, queries, recs, model, pol, size_log2)
        out.append(r)
        print(json.dumps({"stage": "policy",
                          **{k: v for k, v in r.items() if k != "rows"}}), flush=True)

    print(json.dumps({"stage": "tournament", "ranking": [
        {"policy": r["policy"], "top1": r["top1_overall"], "mb": r["index_mb"],
         "ms_per_byte": r["ms_per_byte"], "per_distance": r["per_distance"]}
        for r in sorted(out, key=lambda r: -r["top1_overall"])],
        "winner": max(out, key=lambda r: (r["top1_overall"], -r["index_mb"]))["policy"],
        "reads": "if rare matches or beats big, the ceiling is retention policy "
                 "and not table size, so long-range recall costs no memory"}),
        flush=True)


if __name__ == "__main__":
    main()
