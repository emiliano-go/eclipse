"""Reconcile pack-2^12: narrow the dtypes only, keep the mapping IDENTICAL.

The first packed arm scored 0.583 where it had to tie direct-rare 0.750, so the
port differed from the reference somewhere. Prime suspect: the slot index was
derived from the 31-bit truncated fingerprint instead of the full key, so the
slot map diverged. This version narrows ONLY the dtypes and keeps the
fingerprint exact, making pack-2^12 a strict equivalence test: it must tie
0.750 exactly or the narrowing itself is unsound.

Arms:
  pack-2^12  same slots, 12 B/slot instead of 25 (must tie 0.750)
  pack-2^13  same BYTES of memory as direct-rare, twice the slots
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_policy import build  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


class PackedIndex:
    """Direct-mapped table, rare retention, exact fingerprint, narrow payload."""

    def __init__(self, size_log2=12):
        self.size = 1 << size_log2
        self.nb = torch.zeros(self.size, dtype=torch.int16, device=dev)
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=dev)
        self.cnt = torch.zeros(self.size, dtype=torch.int8, device=dev)
        self.seen = torch.zeros(self.size, dtype=torch.bool, device=dev)

    def store(self, keys, next_bytes):
        for k, v in zip(keys.tolist(), next_bytes.tolist()):
            s = k % self.size
            occ = bool(self.seen[s])
            same = occ and int(self.fp[s]) == k
            if same:
                self.nb[s] = v
                self.cnt[s] = min(int(self.cnt[s]) + 1, 127)
                continue
            if (not occ) or int(self.cnt[s]) > 1:
                self.nb[s] = v
                self.fp[s] = k
                self.cnt[s] = 1
                self.seen[s] = True

    def retrieve(self, keys):
        n = keys.shape[0]
        out_nb = torch.zeros(n, dtype=torch.long, device=dev)
        out_hit = torch.zeros(n, dtype=torch.long, device=dev)
        for i, k in enumerate(keys.tolist()):
            s = k % self.size
            if bool(self.seen[s]) and int(self.fp[s]) == k:
                out_nb[i] = int(self.nb[s])
                out_hit[i] = 1
        return out_nb, out_hit.unsqueeze(-1).float()

    def mb(self):
        return round(self.size * (8 + 2 + 1 + 1) / 1e6, 3)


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
        rows.append({"want": rec["want"], "top1": rank == 1})
    by = {}
    for r in rows:
        by.setdefault(r["want"], []).append(r["top1"])
    return {"arm": label, "index_mb": index.mb(),
            "ms_per_byte": round(wall * 1000 / len(stream), 3),
            "top1": round(sum(r["top1"] for r in rows) / max(1, len(rows)), 4),
            "per_distance": {str(d): round(sum(v) / len(v), 3) for d, v in sorted(by.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=16384)
    ap.add_argument("--distances", default="512,4096,12000")
    ap.add_argument("--per_distance", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    stream, queries, recs = build(a.total,
                                 [int(x) for x in a.distances.split(",")],
                                 a.per_distance, a.seed)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    print(json.dumps({"stage": "setup", "bytes": len(stream), "needles": len(recs)}), flush=True)
    out = []
    for label, bits in (("pack-2^12", 12), ("pack-2^13", 13)):
        r = run_one(stream, queries, recs, model, PackedIndex(bits), label)
        out.append(r)
        print(json.dumps({"stage": "arm", **r}), flush=True)
    print(json.dumps({"stage": "pack_tournament", "ranking": out,
                      "check": "pack-2^12 must tie direct-rare exactly"}), flush=True)


if __name__ == "__main__":
    main()
