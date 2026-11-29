"""Can context be recallable without being processed?

The index is 8-gram -> next byte, and pack_keys is a pure base-261 fold of the
RAW bytes: no weights, no hidden states. So the thing that makes long-range
verbatim recall possible does not need a forward pass at all. Only the learned
delta memories are sequential.

That splits one megabyte into two costs that were being conflated:
  index it  -- host side, vectorized, O(n) arithmetic, milliseconds
  process it -- serial forward passes, ~1.9 ms/byte, half an hour

This test separates them. Same 8192-byte tail fed through the model in both
arms; the only difference is whether the index was pre-filled host-side from
the full megabyte. If recall at 900 KB appears in the prefilled arm and not in
the cold arm, context was recallable without being processed.

Honest caveat: the learned state (delta memories) and the ring/bank only see
the 8192-byte tail in both arms, so this is not "the model saw a megabyte".
It answers exactly one question: is the recall index separable from the
sequential pass? Cross-entropy on the tail is also reported, because a
serving shortcut that is exact on paper can still move graded answers.
"""

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_policy import PolicyIndex, build  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


def host_fill(model, idx, stream, stop):
    """Store every completed 8-gram from stream[0:stop] with no forward pass."""
    ids = torch.tensor([list(stream[:stop])], dtype=torch.long, device=dev)
    keys = model.pack_keys(ids)
    key = keys[0, 7:-1]
    val = ids[0, 8:]
    idx.store(key, val)
    return int(key.numel())


def feed(stream, queries, start, model, idx):
    loop = FastLoop(model, 1, use_graph=True)
    if idx is not None:
        loop.bidx = idx
    qmap = {q - start: k for q, k in queries if q >= start}
    got = {}
    nll = 0.0
    n = 0
    t0 = time.perf_counter()
    for i in range(start, len(stream)):
        lp = loop.step([int(stream[i])], copy_on=True)
        j = i - start
        k = qmap.get(j)
        if k is not None:
            got[k] = lp[0].clone()
        if i + 1 < len(stream) and j not in qmap:
            nll += float(-lp[0, int(stream[i + 1])])
            n += 1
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
    return ({"recall": {str(d): round(sum(v) / len(v), 3)
                        for d, v in sorted(by.items())},
             "top1": round(sum(r["top1"] for r in rows) / max(1, len(rows)), 4),
             "tail_ce": round(nll / max(1, n), 4),
             "ms_per_byte": round(wall * 1000 / (len(stream) - start), 3)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1048576)
    ap.add_argument("--distances", default="1024,10240,102400,512000,900000")
    ap.add_argument("--per_distance", type=int, default=24)
    ap.add_argument("--slots_log2", type=int, default=22)
    ap.add_argument("--tail", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    global recs
    stream, queries, recs = build(a.total,
                                 [int(x) for x in a.distances.split(",")],
                                 a.per_distance, a.seed)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    start = len(stream) - a.tail
    print(json.dumps({"stage": "setup", "stream_bytes": len(stream),
                      "tail_bytes": a.tail, "needles": len(recs),
                      "host_filled_bytes": start}), flush=True)

    idx = PolicyIndex(a.slots_log2, "rare")
    t0 = time.perf_counter()
    nkeys = host_fill(model, idx, stream, start)
    fill_ms = (time.perf_counter() - t0) * 1000
    print(json.dumps({"stage": "host_fill", "keys": nkeys,
                      "fill_ms": round(fill_ms, 1),
                      "per_megabyte_ms": round(fill_ms, 1),
                      "index_mb": idx.mb()}), flush=True)

    out = {}
    for label, use in (("prefilled", idx), ("cold", None)):
        out[label] = feed(stream, queries, start, model, use)
        print(json.dumps({"stage": "arm", "arm": label, **out[label]}),
              flush=True)

    gain = out["prefilled"]["top1"] - out["cold"]["top1"]
    print(json.dumps({
        "stage": "separable",
        "prefilled_top1": out["prefilled"]["top1"],
        "cold_top1": out["cold"]["top1"],
        "recall_gain_from_index_alone": round(gain, 4),
        "host_fill_ms_for_a_megabyte": round(fill_ms, 1),
        "serial_feed_ms_per_byte": out["prefilled"]["ms_per_byte"],
        "reads": "if the prefilled arm recalls the far needles and the cold arm"
                 " does not, context is recallable without being processed, and"
                 " the megabyte costs host arithmetic instead of 2000 seconds",
    }), flush=True)


if __name__ == "__main__":
    main()
