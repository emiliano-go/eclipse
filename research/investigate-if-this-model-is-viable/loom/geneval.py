"""Generalization battery + memory-utilization probe — review 5.

Answers two questions on a trained (curriculum) checkpoint:
  1. GENERALIZATION: does the curriculum's far-delta survive variants the
     curriculum did not train — 1-byte-shifted repeats, multiple occurrences,
     longer distances? A tile-aligned curriculum training a tile-aligned
     index is "unusually favorable" (review 5); the shift test either
     confirms that or shows transfer.
  2. UTILIZATION (the new category): index hit rate (computed externally
     from the stream — deterministic), and each memory's CONTRIBUTION by
     inference ablation — toggle use_index / exact layers off and re-measure
     CE. Availability is not utilization; this measures utilization.

Loads /data/ornith-byte/loom3_<config>.pt (the curriculum checkpoint).
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v2 import Loom2  # noqa: E402
from runv2 import CONFIGS, build_stream, forward_ce  # noqa: E402


def make_stream(va, phrase, put, shift=0, n_occ=1, at=4096, length=4300):
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    s[at:at + 64] = phrase
    if put:
        for occ in range(n_occ):
            off = 64 + occ * 128 + shift
            s[off:off + 64] = phrase
    return s[None].to(dev_global[0])


def index_hits(ids_cpu, T, tile=64):
    """External, deterministic: how many tiles' byte-keys appeared earlier."""
    seen, hits, false_hits = set(), 0, 0
    for t0 in range(0, T, tile):
        key = tuple(ids_cpu[t0:t0 + min(tile, T - t0)])
        if key in seen:
            hits += 1
        else:
            false_hits += 0
        seen.add(key)
    return hits


dev_global = ["cuda"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom3_full_e4.pt")
    ap.add_argument("--config", default="full_e4")
    a = ap.parse_args()
    dev = dev_global[0]
    ck = torch.load(a.ckpt, map_location=dev)
    model = Loom2(d=128, layers=8, **ck["kw"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)

    variants = [
        ("aligned", dict(put=True, shift=0)),
        ("shifted_1b", dict(put=True, shift=1)),
        ("multi_occ_3", dict(put=True, n_occ=3)),
        ("no_copy", dict(put=False)),
    ]
    results = []
    for name, kwv in variants:
        s = make_stream(va, phrase, **kwv)
        ids_cpu = s[0].cpu().tolist()
        hits = index_hits(ids_cpu, s.shape[1])
        row = {"variant": name, "index_hits": hits}
        with torch.no_grad():
            model.use_index = ck["kw"].get("use_index", False)
            exact_states = [blk.exact for blk in model.blocks]
            ce_full, _ = forward_ce(model, s, tail=64)
            row["ce_full"] = round(ce_full, 4)
            # contribution ablations (inference toggles)
            if model.use_index:
                model.use_index = False
                ce_noidx, _ = forward_ce(model, s, tail=64)
                row["ce_index_off"] = round(ce_noidx, 4)
                model.use_index = True
            for blk in model.blocks:
                blk.exact = False
            ce_noexact, _ = forward_ce(model, s, tail=64)
            row["ce_exact_off"] = round(ce_noexact, 4)
            for blk, st in zip(model.blocks, exact_states):
                blk.exact = st
        results.append(row)
        print(json.dumps(row), flush=True)

    d = {r["variant"]: r for r in results}
    base = d["no_copy"]["ce_full"]
    print(json.dumps({
        "summary": {
            "aligned_delta": round(base - d["aligned"]["ce_full"], 4),
            "shifted_delta": round(base - d["shifted_1b"]["ce_full"], 4),
            "multi_delta": round(base - d["multi_occ_3"]["ce_full"], 4),
            "index_contribution_aligned": round(d["aligned"]["ce_index_off"] - d["aligned"]["ce_full"], 4),
            "exact_contribution_aligned": round(d["aligned"]["ce_exact_off"] - d["aligned"]["ce_full"], 4),
        }}), flush=True)


if __name__ == "__main__":
    main()
