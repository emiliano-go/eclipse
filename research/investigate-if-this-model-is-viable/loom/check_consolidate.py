"""Is the consolidation gain real, or tuned on the docs it reports?

consolidate2's lr/steps/tile count were chosen while watching 16 val docs, so
reporting those same docs is selection on the evaluation set. This checks on a
canary range the tuning never touched: docs 100-131.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from consolidate2 import (consolidate, gate_stat, load,  # noqa: E402
                           surprise_tiles)

dev = "cuda"


@torch.no_grad()
def ce_list(model, va, idxs):
    out = []
    for i in idxs:
        ids = torch.as_tensor(va[i][0])[None].to(dev)
        lg, _ = model(ids, ids_cpu=ids.cpu())
        out.append(float(F.cross_entropy(lg[0, :-1].reshape(-1, 260).float(),
                                         ids[0, 1:].reshape(-1))))
    return np.asarray(out)


def main():
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model = load("/data/ornith-byte/loom8_v7.pt").eval()

    dev_idx = list(range(16))
    can_idx = list(range(100, 132))

    tiles = surprise_tiles(model, tr, 24, 512, 12)
    d0 = ce_list(model, va, dev_idx)
    c0 = ce_list(model, va, can_idx)
    res = consolidate(model, tiles, 4, 1e-4, 2.0, "ce")
    d1 = ce_list(model, va, dev_idx)
    c1 = ce_list(model, va, can_idx)

    print(json.dumps({
        "stage": "check",
        "rehearsal": res,
        "dev": {**gate_stat(d0, d1),
                "ce_before": round(float(d0.mean()), 5),
                "ce_after": round(float(d1.mean()), 5)},
        "canary": {**gate_stat(c0, c1),
                   "ce_before": round(float(c0.mean()), 5),
                   "ce_after": round(float(c1.mean()), 5)},
        "n_dev": len(dev_idx), "n_canary": len(can_idx),
    }), flush=True)


if __name__ == "__main__":
    main()
