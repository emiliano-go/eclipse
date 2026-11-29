"""X41 -- neuron-level expert pruning (TENP-style), trapezoidal across depth.

Loads a trained MoE checkpoint, removes hidden neurons from experts by their
projected contribution to the expert output, and measures validation CE against
the bytes actually stored. Less important experts are pruned harder, and the
pattern is trapezoidal: shallow layers lose more neurons than deep ones.
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
import x31_moe as M  # noqa: E402


def importance(w1, w2):
    """Per-neuron score: output-row norm times input-column norm."""
    return w2.norm(dim=2) * w1.norm(dim=1)     # (experts, hidden)


def prune(model, ratio, trapezoid=True):
    """Zero the least important neurons; trapezoid prunes shallow layers harder."""
    total, kept = 0, 0
    with torch.no_grad():
        for li, blk in enumerate(model.blocks):
            r = ratio * (1.0 - 0.6 * li / max(1, len(model.blocks) - 1)) if trapezoid else ratio
            if r <= 0:
                total += blk.mlp.w1.numel() + blk.mlp.w2.numel()
                kept += blk.mlp.w1.numel() + blk.mlp.w2.numel()
                continue
            imp = importance(blk.mlp.w1, blk.mlp.w2)          # (E, H)
            k = max(1, int(imp.shape[1] * (1 - r)))
            keep = imp.topk(k, dim=1).indices                  # (E, k)
            mask1 = torch.zeros_like(blk.mlp.w1)
            mask2 = torch.zeros_like(blk.mlp.w2)
            for e in range(imp.shape[0]):
                mask1[e][:, keep[e]] = 1.0
                mask2[e][keep[e], :] = 1.0
            blk.mlp.w1.mul_(mask1)
            blk.mlp.w2.mul_(mask2)
            total += blk.mlp.w1.numel() + blk.mlp.w2.numel()
            kept += int((mask1.sum() + mask2.sum()).item())
    return total, kept


def val_ce(model, dev, n=16):
    ds = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    vals = []
    with torch.no_grad():
        for i in range(0, n, 8):
            X = torch.stack([torch.as_tensor(ds[j][0]) for j in range(i, i + 8)]).to(dev)
            Y = torch.stack([torch.as_tensor(ds[j][2]) for j in range(i, i + 8)]).to(dev)
            lg = model(X)
            vals.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/x31_moe.pt")
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6])
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev)
    base = None
    for r in a.ratios:
        M.ROUTER_OPEN = True
        model = M.LM().to(dev)
        model.load_state_dict(ck["model"])
        model.eval()
        total, kept = prune(model, r)
        model.eval()
        ce = val_ce(model, dev)
        if base is None:
            base = ce
        mb = kept * 4 / 2**20
        print(json.dumps({"prune": r, "ce": round(ce, 4), "delta_ce": round(ce - base, 4),
                          "expert_mib": round(mb, 1),
                          "vs_full_x": round(total * 4 / 2**20 / mb, 2) if kept else 0}), flush=True)


if __name__ == "__main__":
    main()
