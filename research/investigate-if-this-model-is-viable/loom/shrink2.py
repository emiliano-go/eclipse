"""shrink2.py — combo B from the weights-shrink research: WIDTH-COMPENSATED
sharing. Fewer unique blocks but larger d, at MATCHED TOTAL PARAMS.

Why: shrink1.py showed plain sharing at matched shape costs ~0.39 nats and
rank-16 deltas do not rescue it. The literature (MoEUT 2405.16039: sharing
only competes once per-layer params are compensated; LoopTitan 2611.34821:
the gain lives in network SHAPE, not parameter revisit) predicts the
untested arm is sharing + width compensation, not sharing + deltas.

Arms (same data, steps, lr, batch; total params matched ~1.6M):
  A baseline : 6 distinct blocks, d=128, h=512   (1.61M params — shrink1 ref)
  B wide2     : 2 distinct blocks x 3 applications, d=220, h=880 (~1.61M)
  C wide3     : 3 distinct blocks x 2 applications, d=180, h=720 (~1.61M)

If val CE(wide2 or wide3) ~= baseline at the SAME total params, the unique
weights shrank 3x for free and shape compensation is the real shrink lever.
If both lag baseline, sharing is dead at LOOM's scale, full stop — and the
ship-time route (Matryoshka + QAT) is the only weight-shrink path left.

Usage: accroresolv venv python shrink2.py [--steps 300] [--seeds 2]
Self-contained; reads only existing files.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from shrink1 import Block, RMSNorm  # noqa: E402  (Block: attn+SwiGLU, no deltas when rank=0)

DEV = "cuda"
VOCAB = 260

# (n_unique_blocks, applications_per_block, d, hidden) — block params ~16d^2
# d must be divisible by 8 (4 heads x even head-dim for RoPE's x.chunk(2)).
# Widths chosen just UNDER baseline params: a CE win is then conservative.
SHAPES = {
    "baseline": (6, 1, 128, 512),
    "wide2": (2, 3, 216, 864),
    "wide3": (3, 2, 176, 704),
}


class TinyByteLMWide(nn.Module):
    def __init__(self, n_unique, apps, d, hidden):
        super().__init__()
        self.L = n_unique * apps
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([Block(d, 4, hidden, rank=0) for _ in range(n_unique)])
        self.apps = apps
        self.gains = nn.Parameter(torch.ones(self.L, d))
        self.norm = RMSNorm(d)

    def forward(self, ids):
        x = self.emb(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)
        li = 0
        for _ in range(self.apps):
            for blk in self.blocks:
                x = x * self.gains[li]
                x = blk(x, pos)
                li += 1
        return F.linear(self.norm(x), self.emb.weight)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def run_arm(mode, seed, steps, lr, batch, stream, tr, va):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_unique, apps, d, hidden = SHAPES[mode]
    model = TinyByteLMWide(n_unique, apps, d, hidden).to(DEV)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)

    def val_ce(n_windows=16):
        model.eval()
        ces = []
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            for i in range(n_windows):
                ids = torch.as_tensor(va[i][0])[None].to(DEV)
                nxt = torch.as_tensor(va[i][2])[None].to(DEV)
                lg = model(ids)
                ces.append(float(F.cross_entropy(
                    lg[:, :-1].reshape(-1, VOCAB).float(), nxt[:, 1:].reshape(-1))))
        model.train()
        return float(np.mean(ces))

    t0 = time.time()
    for step in range(steps):
        idx = rng.integers(0, len(tr), batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:stream] for i in idx]).to(DEV)
        nxt = torch.stack([torch.as_tensor(tr[int(i)][2])[:stream] for i in idx]).to(DEV)
        warm = min(1.0, (step + 1) / 15)
        for g in opt.param_groups:
            g["lr"] = lr * warm
        with torch.autocast(DEV, dtype=torch.bfloat16):
            lg = model(ids)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB).float(),
                                   nxt[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0 or step == 0:
            print(json.dumps({"mode": mode, "seed": seed, "step": step + 1,
                              "train_ce": round(float(loss), 4),
                              "val_ce_4w": round(val_ce(4), 4),
                              "sec": round(time.time() - t0, 1)}), flush=True)
    final = val_ce(16)
    rec = {"mode": mode, "seed": seed, "params": n_params,
           "unique_blocks": SHAPES[mode][0],
           "val_ce_final": round(final, 4)}
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    print(json.dumps({"stage": "data", "train_windows": len(tr),
                      "val_windows": len(va)}), flush=True)
    results = []
    for mode in ("baseline", "wide2", "wide3"):
        for seed in range(a.seeds):
            results.append(run_arm(mode, seed, a.steps, a.lr, 8, 1024, tr, va))
    print(json.dumps({"stage": "done", "steps": a.steps, "results": results}),
          flush=True)


if __name__ == "__main__":
    main()
