"""PSAM training and evaluation harness.

Trains on real byte streams with entropy segmentation per document, and reports
held-out cross-entropy. Compares against a byte-aligned ablation (fixed 48-byte
chunks) so claim N1 -- patch-aligned beats byte-aligned at equal cost -- has a
fair control.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/psam")
from byte_agent.shards import TargetDataset  # noqa: E402
from model import PSAM, EntropyModel, segment  # noqa: E402


def fixed_patches(T: int, size: int = 48) -> list[tuple[int, int]]:
    return [(a, min(a + size, T)) for a in range(0, T, size)]


def boundaries(ids: torch.Tensor, ent_model, mode: str, max_len: int) -> list[tuple[int, int]]:
    if mode == "byte":
        return fixed_patches(ids.shape[0], size=max_len)
    ent = ent_model.entropy(ids)
    return segment(ent, min_len=4, max_len=max_len)


def run_epoch(model, ent_model, ds, idx, dev, mode, max_len, opt=None, bs=1, use_d=False):
    total, n = 0.0, 0
    for i in idx:
        ids = torch.as_tensor(ds[i][0]).to(dev)
        patches = boundaries(ids, ent_model, mode, max_len)
        if len(patches) < 4:
            continue
        ent = ent_model.entropy(ids) if use_d else None
        lg = model(ids, patches, entropy=ent)
        loss = F.cross_entropy(lg[:-1].reshape(-1, 260), ids[1:].reshape(-1))
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        total += float(loss)
        n += 1
    return total / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["patch", "byte"], default="patch")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max_len", type=int, default=48)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--global_every", type=int, default=4)
    ap.add_argument("--no_state", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--join_a", action="store_true")
    ap.add_argument("--join_b", action="store_true")
    ap.add_argument("--join_c", action="store_true")
    ap.add_argument("--join_d", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    ent_model = EntropyModel("/data/ornith-byte/psam_trigram.npy")
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = PSAM(layers=a.layers, d=a.d, heads=4, max_len=4096, experts=4,
                 hidden=a.d // 4, global_every=a.global_every,
                 use_state=not a.no_state, join_a=a.join_a, join_b=a.join_b,
                 join_c=a.join_c, join_d=a.join_d).to(dev)
    print(json.dumps({"mode": a.mode, "params": sum(p.numel() for p in model.parameters())}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    order = list(range(400))
    for st in range(a.steps):
        i = order[st % len(order)]
        ids = torch.as_tensor(tr[i][0]).to(dev)
        patches = boundaries(ids, ent_model, a.mode, a.max_len)
        ent = ent_model.entropy(ids) if a.join_d else None
        lg = model(ids, patches, entropy=ent)
        loss = F.cross_entropy(lg[:-1].reshape(-1, 260), ids[1:].reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 50 == 0:
            print(f"  [{a.mode}] step {st:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        ce, n = run_epoch(model, ent_model, va, range(16), dev, a.mode, a.max_len,
                          use_d=a.join_d)
    print(json.dumps({"joins": "-".join(k for k, v in [("A", a.join_a), ("B", a.join_b),
                                                      ("C", a.join_c), ("D", a.join_d)] if v) or "none",
                      "mode": a.mode, "global_every": a.global_every,
                      "state": not a.no_state, "seed": a.seed,
                      "val_ce": round(ce, 4), "docs": n,
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}), flush=True)
    if a.out:
        torch.save({"model": model.state_dict(), "mode": a.mode}, a.out)


if __name__ == "__main__":
    main()
