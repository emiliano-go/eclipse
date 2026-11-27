"""X9 -- end-to-end: does a memory pathway let a small model LEARN a task that
local attention cannot see?

Task: each document writes 16 key:value pairs in its first 64 bytes, then 256
bytes of filler, then 12 queries "K?" whose answer is the value from the
prefix. Local window = 128 bytes, so at query time the pairs are far outside
the window. Two models, identical except for the memory path:

  local    causal local attention, window 128
  memory   same, plus K/V injected at layers 4-5 from the layer-4 states of
           the prefix block (positions 0-63), learned projections

If "memory" scores well above "local" on held-out documents, a memory pathway
teaches the model something it otherwise cannot learn. If both are at chance,
the pathway does not help even in the easiest possible setting.

Run: /data/ornith-byte/venv/bin/python experiments/x9_memory_task.py
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

SEQ, PREFIX, FILLER, WINDOW = 512, 64, 256, 128
N_PAIRS, N_Q = 16, 12
STEPS = int(os.environ.get("STEPS", 4000))
BATCH = 8
LR = 3e-4
D, LAYERS, HEADS, FFN = 256, 6, 4, 1024
MEM_LAYERS = tuple(int(x) for x in os.environ.get("MEM_LAYERS", "4,5").split(","))
SRC_LAYER = int(os.environ.get("SRC_LAYER", "3"))   # -1 = embeddings
LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = b"0123456789"


def make_doc(rng):
    keys = rng.choice(26, N_PAIRS, replace=False)
    vals = rng.integers(0, 10, N_PAIRS)
    prefix = b"".join(bytes([LETTERS[k], 58, DIGITS[v], 59]) for k, v in zip(keys, vals))
    filler = np.frombuffer(LETTERS, np.uint8)[rng.integers(0, 26, FILLER)].tobytes()
    qs = rng.choice(N_PAIRS, N_Q, replace=False)
    body, ans = bytearray(), []
    pos = PREFIX + FILLER
    for i in qs:
        body += bytes([LETTERS[keys[i]], 63])
        pos += 2
        ans.append(pos)                       # answer byte position
        body += bytes([DIGITS[vals[i]]])
        pos += 1
    doc = prefix + filler + bytes(body)
    return doc, ans


def make_batch(rng, n):
    X, Y, A = [], [], []
    for _ in range(n):
        doc, ans = make_doc(rng)
        buf = np.full(SEQ, 46, dtype=np.int64)          # '.' padding
        buf[:len(doc)] = np.frombuffer(doc, np.uint8)
        tgt = np.full(SEQ, -100, dtype=np.int64)
        tgt[:-1] = buf[1:]
        X.append(buf); Y.append(tgt); A.append(ans)
    return torch.tensor(np.stack(X)), torch.tensor(np.stack(Y)), A


class MemAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, SEQ, 10_000.0)

    def forward(self, x, positions, mem=None):
        b, seq, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)), positions)
        k = self.rope(self.k_norm(k.view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)), positions)
        v = v.view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)
        total = seq
        if mem is not None:
            mk, mv = mem
            k = torch.cat([k, mk], dim=2)
            v = torch.cat([v, mv], dim=2)
            total = k.shape[2]
        i = torch.arange(seq, device=x.device)[:, None]
        j = torch.arange(total, device=x.device)[None, :]
        mask = (j <= i) & (j >= (i - (WINDOW - 1)))
        if mem is not None:
            mask = mask | (j >= seq)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = MemAttention()
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x, pos, mem=None):
        x = x + self.attn(self.n1(x), pos, mem)
        return x + self.mlp(self.n2(x))


class TinyLM(nn.Module):
    def __init__(self, use_memory):
        super().__init__()
        self.use_memory = use_memory
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = RMSNorm(D)
        if use_memory:
            self.wk = nn.ModuleDict({str(L): nn.Linear(D, D, bias=False) for L in MEM_LAYERS})
            self.wv = nn.ModuleDict({str(L): nn.Linear(D, D, bias=False) for L in MEM_LAYERS})

    def forward(self, ids):
        x = self.emb(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)
        mem_src = x[:, :PREFIX] if self.use_memory and SRC_LAYER < 0 else None
        for L, blk in enumerate(self.blocks):
            mem = None
            if self.use_memory and mem_src is not None and L in MEM_LAYERS:
                mk = self.wk[str(L)](mem_src)
                mv = self.wv[str(L)](mem_src)
                mk = mk.view(mk.shape[0], mk.shape[1], HEADS, D // HEADS).transpose(1, 2)
                mv = mv.view(mv.shape[0], mv.shape[1], HEADS, D // HEADS).transpose(1, 2)
                mem = (mk, mv)
            x = blk(x, pos, mem)
            if self.use_memory and L == SRC_LAYER:
                mem_src = x[:, :PREFIX]
        return F.linear(self.norm(x), self.emb.weight)


def acc_on_answers(logits, X, A):
    pred = logits.argmax(-1)
    tot = cor = 0
    for b, ans in enumerate(A):
        for p in ans:
            cor += int(pred[b, p - 1] == X[b, p])
            tot += 1
    return cor / max(tot, 1)


def train(use_memory, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(use_memory).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    n_par = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    for step in range(STEPS):
        X, Y, _ = make_batch(rng, BATCH)
        logits = model(X.to(dev))
        loss = F.cross_entropy(logits.reshape(-1, 260), Y.to(dev).reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  [{'mem' if use_memory else 'loc'}] step {step:4d} loss {loss.item():.3f} "
                  f"({time.time()-t0:.0f}s, {n_par/1e6:.1f}M params)")
    model.eval()
    with torch.no_grad():
        accs = []
        for _ in range(20):
            X, Y, A = make_batch(np.random.default_rng(1234), 16)
            accs.append(acc_on_answers(model(X.to(dev)), X, A))
    return float(np.mean(accs)), n_par, time.time() - t0


def main():
    out = {}
    for mem in (False, True):
        acc, n, dt = train(mem)
        out[mem] = acc
        print(f"{'memory' if mem else 'local '}: held-out answer accuracy {acc:.3f}  "
              f"({n/1e6:.1f}M params, {dt:.0f}s)")
    print(f"\nmemory - local = {out[True] - out[False]:+.3f}")


if __name__ == "__main__":
    main()
