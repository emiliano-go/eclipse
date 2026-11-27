"""X21 -- hierarchical pooling prototype (the H-Net lever at our scale).

Bytes are pooled S:1 into chunks by a learned gate, two tiled-attention layers
run over the chunk sequence, and the chunk outputs are broadcast back to bytes
before the local-window stack. This tests the one H-Net claim that is cheap to
replicate: does cutting the sequence by S at an intermediate level help, at
6M parameters and a 3,000-step budget, on real byte text?

Comparison arms (same data, steps, seed):
  flat   local-window stack only            (6 blocks, measured separately)
  hier   4 byte blocks + 2 chunk blocks     (this file)
  pool   4 byte blocks + pooling, no chunk layers (ablation)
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

D, LAYERS_BYTE, LAYERS_CHUNK, HEADS, FFN = 256, 4, 2, 4, 1024
WINDOW, STRIDE = 64, 4


class HierBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = TiledAttn("tiled")
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = TiledAttn("tiled")
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class HierLM(nn.Module):
    def __init__(self, hier=True):
        super().__init__()
        self.hier = hier
        self.emb = nn.Embedding(260, D)
        self.byte_blocks = nn.ModuleList([Block() for _ in range(LAYERS_BYTE)])
        if hier:
            self.gate = nn.Linear(D, 1)
            self.chunk_blocks = nn.ModuleList([HierBlock() for _ in range(LAYERS_CHUNK)])
            self.up = nn.Linear(D, D, bias=False)
        self.norm = RMSNorm(D)

    def pool(self, x):
        b, L, d = x.shape
        n = L // STRIDE
        xr = x[:, : n * STRIDE].view(b, n, STRIDE, d)
        w = torch.sigmoid(self.gate(xr)).clamp_min(1e-3)      # (b,n,S,1) learned gates
        chunk = (xr * w).sum(2) / w.sum(2)                    # (b,n,d)
        return chunk, w

    def forward(self, ids):
        x = self.emb(ids)
        if self.hier:
            # causal shift: chunk k summarises bytes [kS-S, kS-1] only, so a byte
            # at position t only ever sees summaries of strictly earlier bytes
            xs = F.pad(x, (0, 0, 1, 0))[:, :-1]          # shift right by one byte
            xs = F.pad(xs, (0, 0, STRIDE, 0))[:, :x.shape[1]]
            chunk, w = self.pool(xs)
            c = chunk
            for blk in self.chunk_blocks:
                c = blk(c)
            # broadcast chunk outputs back over the bytes they came from
            up = self.up(c).repeat_interleave(STRIDE, dim=1)
            x = x + up
            x = x[:, : ids.shape[1]]
        for blk in self.byte_blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.emb.weight)


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["hier", "pool"], default="hier")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = HierLM(hier=(a.arm == "hier")).to(dev)
    import byte_agent.model as BM
    for m in list(model.byte_blocks) + (list(model.chunk_blocks) if a.arm == "hier" else []):
        m.attn.rope = BM.RoPE(m.attn.head_dim, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    t0 = time.time()
    for step in range(a.steps):
        X, Y = windows(tr, rng.integers(0, len(tr), a.batch), dev)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  [{a.arm}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X, Y = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    ce = float(np.mean(ces))
    print(json.dumps({"arm": a.arm, "steps": a.steps, "seq": a.seq,
                      "val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
