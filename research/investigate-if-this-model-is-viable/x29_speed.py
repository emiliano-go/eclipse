"""X29 -- where the 9% MFU goes: throughput of four training configurations.

Same 12-layer, 256-wide, 4-head model, seq 1024, batch 8, real byte text:

  tiled      current path: 192 small SDPA launches per forward
  dense      one fused causal SDPA per layer
  dense+cc   torch.compile(mode=reduce-overhead)
  dense+cc+bf16  compile plus autocast

Reports tokens/second for the training step (forward + backward + optimiser).
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from x24_headlocal import windowed  # noqa: E402

D, LAYERS, HEADS, FFN, WINDOW = 256, 12, 4, 1024, 64


class Attn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.hd = D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.rope = RoPE(self.hd, 4096, 10_000.0)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, HEADS, self.hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, HEADS, self.hd).transpose(1, 2)), pos)
        v = v.view(b, seq, HEADS, self.hd).transpose(1, 2)
        if self.mode == "tiled":
            y = windowed(q, k, v, WINDOW)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = Attn(mode)
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(mode) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.emb.weight)


def run(label, mode, compile_it, bf16, steps, seq, bs, dev):
    torch.manual_seed(0)
    m = LM(mode).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    if compile_it:
        m = torch.compile(m, mode="reduce-overhead")
    X = torch.randint(0, 250, (bs, seq), device=dev)
    Y = torch.randint(0, 250, (bs, seq), device=dev)
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            lg = m(X)
            loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(3):          # warmup incl. compile
        step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {"config": label, "tok_s": round(steps * bs * seq / dt / 1000, 1),
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda"
    cfgs = [("tiled", "tiled", False, False),
            ("dense", "dense", False, False),
            ("dense+bf16", "dense", False, True),
            ("dense+compile", "dense", True, False),
            ("dense+compile+bf16", "dense", True, True),
            ("tiled+compile+bf16", "tiled", True, True)]
    for label, mode, cc, bf in cfgs:
        try:
            print(json.dumps(run(label, mode, cc, bf, a.steps, a.seq, a.batch, dev)), flush=True)
        except Exception as e:
            print(json.dumps({"config": label, "error": str(e)[:120]}), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
