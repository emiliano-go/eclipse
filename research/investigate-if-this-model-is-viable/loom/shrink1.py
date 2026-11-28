"""shrink1.py — can cross-layer weight sharing + per-layer low-rank deltas
make a byte-level LM need fewer weights without losing quality?

Literature cross-reference tested here:
  MoEUT (2405.16039): shared-layer transformers become competitive on LM once
    the right per-layer specialization exists — but it uses MoE, at 60M+.
  Basis Sharing (2410.03765) / ASLoRA (2412.10135): per-layer low-rank deltas
  on a shared core are used for COMPRESSION of trained models / fine-tuning.
  LoopTitan (2611.34821): parameter revisit alone buys ~nothing; the gain is
  in network shape + specialization, under Muon.
  Nobody has tested: from-scratch byte-level LM where the whole block stack is
  ONE shared block plus zero-init rank-r per-layer deltas on every linear
  weight (qkv, out, w1, w2) — "uniform core, cheap specialization".

Arms (same shape/depth/FLOPs, same data, same steps — only params differ):
  A baseline : 6 per-layer blocks, d=128, h=512 (the LOOM base shape).
  B shared+delta : ONE block + rank-16 zero-init deltas per layer application
      (starts exactly equal to arm C, specializes during training).
  C pure-shared  : ONE block reused 6x, no deltas (the ALBERT control).

If val CE(B) ~= val CE(A) with ~35% of A's weights, sharing+deltas is a real
shrink lever for LOOM. If C ~= B, the deltas are useless. If C >> A, plain
ALBERT recycling fails at this scale (expected from LoopTitan/MoEUT).

Usage: /data/ornith-byte/venv/bin/python shrink1.py [--steps 300] [--seeds 2]
Self-contained: only reads existing files; writes nothing.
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
from byte_agent.shards import TargetDataset  # noqa: E402

DEV = "cuda"
VOCAB = 260


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.g, self.eps)


class RoPE(nn.Module):
    def __init__(self, hd, theta=10_000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        self.register_buffer("inv", inv)

    def forward(self, x, pos):
        fr = torch.outer(pos.float(), self.inv.to(x.device))
        cos, sin = fr.cos().to(x.dtype)[None], fr.sin().to(x.dtype)[None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class DeltaLinear(nn.Module):
    """y = xW^T + b  with  W_eff = W + A_l @ B_l  (zero-init delta)."""

    def __init__(self, d_in, d_out, rank=0, bias=False):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=bias)
        self.rank = rank
        if rank > 0:
            # A (d_out, r) zero-init  ->  delta weight is exactly 0 at start
            self.A = nn.Parameter(torch.zeros(d_out, rank))
            self.B = nn.Parameter(torch.randn(rank, d_in) * 0.02)

    def forward(self, x):
        y = self.lin(x)
        if self.rank > 0:
            y = y + (x @ self.B.T) @ self.A.T
        return y


class Block(nn.Module):
    """One transformer block. `share=True` blocks are applied L times,
    each time with its own zero-init deltas and input gain."""

    def __init__(self, d, heads, hidden, rank=0):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.qkv = DeltaLinear(d, 3 * d, rank)
        self.out = DeltaLinear(d, d, rank)
        self.w1 = DeltaLinear(d, 2 * hidden, rank)
        self.w2 = DeltaLinear(hidden, d, rank)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.rope = RoPE(self.hd)
        self.rank = rank

    def forward(self, x, pos):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.rope(self.qn(q.view(B, T, self.h, self.hd).transpose(1, 2)), pos)
        k = self.rope(self.kn(k.view(B, T, self.h, self.hd).transpose(1, 2)), pos)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, d))
        hh = self.w1(self.n2(x))
        gate, up = hh.chunk(2, dim=-1)
        x = x + self.w2(F.silu(gate) * up)
        return x


class TinyByteLM(nn.Module):
    def __init__(self, mode, d=128, layers=6, heads=4, hidden=512, rank=16):
        super().__init__()
        self.mode, self.L = mode, layers
        self.emb = nn.Embedding(VOCAB, d)
        if mode == "baseline":
            self.blocks = nn.ModuleList([Block(d, heads, hidden) for _ in range(layers)])
        else:
            self.core = Block(d, heads, hidden, rank=rank if mode == "shared_delta" else 0)
            # per-layer input gains (cheap specialization, L*d params)
            self.gains = nn.Parameter(torch.ones(layers, d))
        self.norm = RMSNorm(d)

    def forward(self, ids):
        x = self.emb(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)
        if self.mode == "baseline":
            for blk in self.blocks:
                x = blk(x, pos)
        else:
            for li in range(self.L):
                x = x * self.gains[li]
                x = self.core(x, pos)
        return F.linear(self.norm(x), self.emb.weight)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def run_arm(mode, seed, steps, lr, batch, stream, tr, va, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyByteLM(mode).to(DEV)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    n_train = len(tr)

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

    v0 = val_ce(4)
    t0 = time.time()
    for step in range(steps):
        idx = rng.integers(0, n_train, batch)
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
            ce = val_ce(4)
            msg = {"mode": mode, "seed": seed, "step": step + 1,
                   "train_ce": round(float(loss), 4), "val_ce_4w": round(ce, 4),
                   "sec": round(time.time() - t0, 1)}
            print(json.dumps(msg), flush=True)
            log.append(msg)
    final = val_ce(16)
    rec = {"mode": mode, "seed": seed, "params": n_params,
           "val_ce_final": round(final, 4), "val_ce_init": round(v0, 4)}
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    print(json.dumps({"stage": "data", "train_windows": len(tr),
                      "val_windows": len(va)}), flush=True)
    log, results = [], []
    for mode in ("baseline", "shared_delta", "pure_shared"):
        for seed in range(args.seeds):
            results.append(run_arm(mode, seed, args.steps, args.lr, 8, 1024, tr, va, log))
    summary = {"stage": "done", "steps": args.steps, "results": results}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
