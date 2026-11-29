"""Do the reference forward and the streaming loop compute the same model?

runv6.py trains with `model(ids, ...)`, which reaches Loom6.forward, and that
appends every tile summary to the bank with torch.cat and no cap. FastLoop,
which every measurement tonight used, keeps bank_cap=64 in a ring. After tile
64 the two are different models, and the trained bank gate sits open at 0.939,
so the bank is not idle.

This measures both paths on the same stream, position by position, with the
persistent index disabled in both so that the bank is the only difference. The
prediction is exact: identical up to byte 4096 and divergent after it.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

CKPT = "/data/ornith-byte/loom8_v7.pt"
TILE = 64


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        if any(int(b) == 257 for b in row[1:]):
            cur.extend(int(b) for b in row)
            runs.append(cur)
            cur = []
        else:
            cur.extend(int(b) for b in row)
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def ce_reference(model, stream):
    ids = torch.tensor([stream], dtype=torch.long, device="cuda")
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, bank = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    wall = time.perf_counter() - t0
    lp = torch.log_softmax(logits.float(), dim=-1)[0]
    tgt = ids[0, 1:]
    ce = (-lp[:-1].gather(1, tgt[:, None]).squeeze(1)).cpu().numpy()
    # forward returns bank_reads: one readout vector per tile, so its length is
    # the number of summaries the reference path attended over.
    return ce, wall, (None if bank is None else len(bank))


def ce_stream(model, stream):
    loop = FastLoop(model, 1, use_graph=True)
    out = []
    t0 = time.perf_counter()
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=False)
        out.append(float(-lp[0, int(stream[i + 1])]))
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=65536)
    a = ap.parse_args()

    doc = longest_document()
    stream = doc[:a.total]
    model = load_model(CKPT)

    ref, w_ref, n_bank = ce_reference(model, stream)
    print(json.dumps({"stage": "reference_done", "bytes": len(stream),
                      "sec": round(w_ref, 2), "tiles": n_bank}), flush=True)
    st, w_st = ce_stream(model, stream)

    ref = np.asarray(ref, dtype=np.float64)
    st = np.asarray(st, dtype=np.float64)
    n = min(len(ref), len(st))
    ref, st = ref[:n], st[:n]
    d = np.abs(ref - st)
    cut = TILE * 64

    print(json.dumps({
        "stage": "paths",
        "bytes": n,
        "tiles": n // TILE,
        "bank_entries_reference": n_bank,
        "bank_cap_stream": 64,
        "ce_reference": round(float(ref.mean()), 5),
        "ce_stream": round(float(st.mean()), 5),
        "mean_abs_diff": round(float(d.mean()), 5),
        "max_abs_diff": round(float(d.max()), 5),
        "identical_before_4096": bool(float(d[:min(cut, n)].max()) == 0.0),
        "mean_abs_diff_after_4096": (round(float(d[cut:].mean()), 5)
                                     if n > cut else None),
        "sec_reference": round(w_ref, 2),
        "sec_stream": round(w_st, 2),
        "reads": "identical before tile 64 means the bank cap is the only "
                 "divergence between what was trained and what was measured",
    }), flush=True)


if __name__ == "__main__":
    main()
