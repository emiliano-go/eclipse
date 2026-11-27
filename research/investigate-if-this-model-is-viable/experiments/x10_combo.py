"""X10 -- factorial ablation on real text: which mechanisms compose?

One harness, flags for each paper's mechanism, identical data / steps / seed:

  --dca     depth-mixing residuals (learned softmax weights over all earlier layers)
  --gates   per-sublayer learned gates + L1 penalty (Carving-style pruning pressure)
  --memory  all-layer K/V memory read from the window's own first 64 tokens

Trained on native symbols from targets/train-full, evaluated on val-full.
Prints one JSON line so runs can be ranked mechanically.

  python experiments/x10_combo.py --dca --gates --memory --steps 3000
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
from byte_agent.shards import TargetDataset  # noqa: E402
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

SEQ, WINDOW = 512, 128
D, LAYERS, HEADS, FFN = 256, 6, 4, 1024
BATCH, LR = 8, 3e-4
MEM_TOKENS = 64
import os as _os
_GATE_INIT = float(_os.environ.get("GATE_INIT", "2.0"))


def make_attn():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads, self.head_dim = HEADS, D // HEADS
            self.qkv = nn.Linear(D, 3 * D, bias=False)
            self.out = nn.Linear(D, D, bias=False)
            self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
            self.rope = RoPE(self.head_dim, SEQ, 10_000.0)

        def forward(self, x, positions, mem=None):
            b, seq, _ = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            hs, hd = self.n_heads, self.head_dim
            q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), positions)
            k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), positions)
            v = v.view(b, seq, hs, hd).transpose(1, 2)
            total = seq
            if mem is not None:
                k = torch.cat([k, mem[0]], dim=2); v = torch.cat([v, mem[1]], dim=2)
                total = k.shape[2]
            i = torch.arange(seq, device=x.device)[:, None]
            j = torch.arange(total, device=x.device)[None, :]
            mask = (j <= i) & (j >= (i - (WINDOW - 1)))
            if mem is not None:
                mask = mask | (j >= seq)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
            return self.out(y.transpose(1, 2).reshape(b, seq, -1))
    return Attn()


class Combo(nn.Module):
    def __init__(self, dca, gates, memory):
        super().__init__()
        self.dca, self.gates, self.memory = dca, gates, memory
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList()
        for _ in range(LAYERS):
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(D), "n2": RMSNorm(D), "attn": make_attn(),
                "mlp": SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())}))
        self.norm = RMSNorm(D)
        if dca:
            self.alpha = nn.Parameter(torch.zeros(LAYERS, LAYERS + 1))
            with torch.no_grad():
                for L in range(LAYERS):
                    self.alpha[L, L] = 4.0
        if gates:
            self.theta = nn.Parameter(torch.full((LAYERS, 2), float(_GATE_INIT)))
        if memory:
            self.wk = nn.ModuleDict({str(L): nn.Linear(D, D, bias=False) for L in range(LAYERS)})
            self.wv = nn.ModuleDict({str(L): nn.Linear(D, D, bias=False) for L in range(LAYERS)})

    def forward(self, ids, mem_src=None):
        h0 = self.emb(ids)
        outs = [h0]
        pos = torch.arange(ids.shape[1], device=ids.device)
        pen = torch.zeros((), device=ids.device)
        for L, blk in enumerate(self.blocks):
            x = outs[-1]
            if self.dca:
                w = torch.softmax(self.alpha[L, :len(outs)], dim=0)
                x = sum(w[k] * outs[k] for k in range(len(outs)))
            mem = None
            if self.memory and mem_src is not None:
                hs, hd = HEADS, D // HEADS
                mk = self.wk[str(L)](mem_src).view(mem_src.shape[0], mem_src.shape[1], hs, hd).transpose(1, 2)
                mv = self.wv[str(L)](mem_src).view(mem_src.shape[0], mem_src.shape[1], hs, hd).transpose(1, 2)
                mem = (mk, mv)
            h = blk["attn"](blk["n1"](x), pos, mem)
            if self.gates:
                g1 = torch.sigmoid(self.theta[L, 0])
                x = x + g1 * h
                pen = pen + g1
            else:
                x = x + h
            m = blk["mlp"](blk["n2"](x))
            if self.gates:
                g2 = torch.sigmoid(self.theta[L, 1])
                x = x + g2 * m
                pen = pen + g2
            else:
                x = x + m
            outs.append(x)
        return F.linear(self.norm(outs[-1]), self.emb.weight), pen


def batch(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dca", action="store_true")
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--l1", type=float, default=0.02)
    ap.add_argument("--gate-init", type=float, default=None)
    ap.add_argument("--gate-params", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=SEQ)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=SEQ)
    global _GATE_INIT
    if a.gate_init is not None:
        _GATE_INIT = a.gate_init
    model = Combo(a.dca, a.gates, a.memory).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    t0 = time.time()
    for step in range(a.steps):
        X, Y = batch(tr, rng.integers(0, len(tr), BATCH), dev)
        bnk = model.emb(X[:, :MEM_TOKENS]) if a.memory else None
        logits, pen = model(X, bnk)
        loss = F.cross_entropy(logits.reshape(-1, 260), Y.reshape(-1))
        total = loss + (a.l1 * pen / (2 * LAYERS) if a.gates else 0.0)
        opt.zero_grad(); total.backward(); opt.step()
    model.eval()
    ces, gates = [], []
    with torch.no_grad():
        for i in range(0, 128, BATCH):
            X, Y = batch(va, range(i, i + BATCH), dev)
            bnk = model.emb(X[:, :MEM_TOKENS]) if a.memory else None
            lg, pen = model(X, bnk)
            ces.append(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1)).item())
            if a.gates:
                gates.append([float(torch.sigmoid(model.theta[L, k])) for L in range(LAYERS) for k in range(2)])
    ce = float(np.mean(ces))
    print(json.dumps({"dca": a.dca, "gates": a.gates, "memory": a.memory, "steps": a.steps,
                      "val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "params": sum(p.numel() for p in model.parameters()),
                      "mean_gate": round(float(np.mean(gates)), 3) if gates else None,
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
