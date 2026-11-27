"""X23 -- straight-through L0 gates on a 12-layer windowed stack.

Each of the 24 sublayers (attention and MLP per block) gets a hard-concrete gate
(Louizos et al. 2018): the forward pass uses a hard 0/1 decision, the backward
pass sees the relaxed probability, and an L0 penalty on P(gate open) pushes the
model to switch sublayers off.

This is the test section 17 could not run: with a sigmoid + L1 the gate never
moved off its initialisation, so nothing was ever pruned. Here the decision is
hard from step 0 and the penalty acts on the expected number of open gates.

Reports val CE, how many of the 24 gates stayed open, and which layers closed.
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
from byte_agent.model import RMSNorm, SwiGLU  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from x19_tiled import TiledAttn  # noqa: E402

D, LAYERS, FFN = 256, 12, 1024
GAMMA, ZETA, BETA = -0.1, 1.1, 2.0 / 3.0


class HardConcrete(nn.Module):
    def __init__(self, init_log_alpha=2.0):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.full((), float(init_log_alpha)))

    def forward(self):
        u = torch.rand_like(self.log_alpha).clamp(1e-8, 1 - 1e-8)
        s = torch.sigmoid((u.log() - (1 - u).log() + self.log_alpha) / BETA)
        sbar = (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)
        z = (sbar > 0.5).to(sbar.dtype)
        return z + sbar - sbar.detach()          # straight-through

    def p_open(self):
        return torch.sigmoid(self.log_alpha - BETA * np.log(-GAMMA / ZETA))

    def hard(self):
        s = torch.sigmoid(self.log_alpha)
        return float(((s * (ZETA - GAMMA) + GAMMA).clamp(0, 1) > 0.5).item())


class GatedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = TiledAttn("tiled")
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())
        self.g_attn = HardConcrete()
        self.g_mlp = HardConcrete()

    def forward(self, x):
        ga, gm = self.g_attn(), self.g_mlp()
        h = self.attn(self.n1(x))
        x = x + ga * h
        m = self.mlp(self.n2(x))
        return x + gm * m


class GatedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([GatedBlock() for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.emb.weight)

    def l0(self):
        return sum(blk.g_attn.p_open() + blk.g_mlp.p_open() for blk in self.blocks)

    def open_gates(self):
        return [blk.g_attn.hard() + blk.g_mlp.hard() for blk in self.blocks]


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--gate-lr", type=float, default=0.01)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = GatedLM().to(dev)
    for blk in model.blocks:
        blk.g_attn.log_alpha.data.fill_(1.0)
        blk.g_mlp.log_alpha.data.fill_(1.0)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, a.seq, 10_000.0).to(dev)
    gate_params = [p for n, p in model.named_parameters() if "log_alpha" in n]
    other = [p for n, p in model.named_parameters() if "log_alpha" not in n]
    opt = torch.optim.AdamW([
        {"params": other, "lr": a.lr, "weight_decay": 0.01},
        {"params": gate_params, "lr": a.gate_lr, "weight_decay": 0.0},
    ])
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    t0 = time.time()
    for step in range(a.steps):
        X, Y = windows(tr, rng.integers(0, len(tr), a.batch), dev)
        lg = model(X)
        ce = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        loss = ce + a.lam * model.l0() / (2 * LAYERS)
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  step {step:4d} ce {ce.item():.4f} l0 {model.l0().item():.1f}/24 "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X, Y = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    ce = float(np.mean(ces))
    gates = model.open_gates()
    print(json.dumps({"val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "open_gates": sum(gates), "per_layer": gates,
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
