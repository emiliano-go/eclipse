"""X42 -- is "constant memory becomes a lookup table" true?

TASK: a stream of symbols from {0,1,2,3}. After each symbol the model must emit
the running parity of the number of 0s seen so far (0 or 1). The target is
fixed by the whole prefix, so any model that only sees the last W symbols cannot
compute it once the stream is longer than W -- it can only memorise (symbol,
output) pairs it saw in training.

Two arms, identical except for attention:
  window  attends the last 128 positions only   (constant memory)
  full    attends the whole prefix              (growing memory)

A model that generalises recomputes parity at any length. A lookup table
collapses beyond the length and window it was trained on.
"""
import argparse
import json
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

D, LAYERS, HEADS, FFN, W = 128, 4, 4, 512, 128
HD = D // HEADS
VOCAB = 7           # 0..3 symbols, 4 = query, 5/6 = parity answer


class Attn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(HD), RMSNorm(HD)
        self.rope = RoPE(HD, 8192, 10_000.0)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, HEADS, HD).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, HEADS, HD).transpose(1, 2)), pos)
        v = v.view(b, seq, HEADS, HD).transpose(1, 2)
        if self.mode == "window":
            i = torch.arange(seq, device=x.device)
            mask = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - W)
        else:
            i = torch.arange(seq, device=x.device)
            mask = i[None, :] <= i[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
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
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList([Block(mode) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return F.linear(self.norm(x), self.emb.weight)


def make(batch, n_pairs, dev, rng):
    """Symbols first, then a query token, then the parity of the WHOLE prefix.

    Nothing in the symbol stream carries the running state, so the answer cannot
    be read off the last few tokens -- it has to be accumulated over the prefix.
    """
    sym = torch.randint(0, 4, (batch, n_pairs), generator=rng).to(dev)
    par = ((sym == 0).sum(1) % 2) + 5
    q = torch.full((batch, 1), 4, device=dev)
    return torch.cat([sym, q, par.unsqueeze(1)], dim=1)


def evaluate(model, dev, rng, n_pairs):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        seq = make(16, n_pairs, dev, rng)
        lg = model(seq[:, :-1])
        pred = lg[:, n_pairs]
        gold = seq[:, n_pairs + 1]
        correct += (pred.argmax(-1) == gold).sum().item()
        total += gold.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["window", "full"], default="window")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--train_pairs", type=int, default=128)
    ap.add_argument("--tests", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    model = LM(a.mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for st in range(a.steps):
        seq = make(8, a.train_pairs, dev, rng)
        lg = model(seq[:, :-1])
        pred = lg[:, a.train_pairs]
        gold = seq[:, a.train_pairs + 1]
        loss = F.cross_entropy(pred.reshape(-1, VOCAB), gold.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if st % 200 == 0:
            print(f"  [{a.mode}] step {st} loss {loss.item():.4f}", flush=True)
    out = {"mode": a.mode, "train_pairs": a.train_pairs}
    for t in a.tests:
        out[f"acc@{t}"] = round(evaluate(model, dev, rng, t), 3)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
