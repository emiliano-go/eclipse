"""X12 -- the setting HOLA is designed for: recall a needle that is far outside
the attention window, and measure whether a bounded exact cache recovers what
local attention loses, at a fraction of full attention's cost.

Three arms, identical model, data and budget:
  full   full causal attention over the whole 1024 bytes
  local  causal attention, window 128
  cache  local attention + exact cache written by surprise (top-B positions)
         and read by a separate cross-attention with RMSNorm-gamma

Task: 1024 filler letters, an 8-byte needle from a different alphabet at a
random position in [384, 700], then "?" and 8 answer slots whose target is the
needle. Window 128 means local attention cannot see the needle at answer time.

Run: python experiments/x12_needle.py --mode cache --steps 2000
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
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

SEQ, WINDOW, NEEDLE, N_GROUPS, VAL = 512, 64, 4, 4, 2
D, LAYERS, HEADS, FFN = 256, 6, 4, 1024
CACHE_B = 24
LOWER = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz", np.uint8)
RARE = np.frombuffer(b"0123456789+-*/=%#@&", np.uint8)
QS = ord("?")
PAD = ord(".")


def make_doc(rng):
    """4 needles planted in [150,250]; 4 queries from 350 on; window 64 can't see them."""
    buf = np.full(SEQ, PAD, dtype=np.int64)
    body = 350
    buf[:body] = LOWER[rng.integers(0, len(LOWER), body)]
    # each group is a key (4 rare bytes) followed by its value (2 rare bytes)
    needles, npos = [], []
    for i in range(N_GROUPS):
        pos = 150 + i * 30 + int(rng.integers(0, 20))
        key = RARE[rng.integers(0, len(RARE), 4)]
        val = RARE[rng.integers(0, len(RARE), VAL)]
        buf[pos:pos + 4] = key
        buf[pos + 4:pos + 4 + VAL] = val
        needles.append((key, val))
        npos.extend(range(pos + 4, pos + 4 + VAL))
    # query = the key; the model must produce the value (content-addressed recall)
    ans, cur = [], body
    for key, val in needles:
        buf[cur:cur + 4] = key; cur += 4
        ans.extend(range(cur, cur + VAL))
        buf[cur:cur + VAL] = val; cur += VAL
    return buf, ans, npos, needles[0][0]


def make_batch(rng, n):
    X, A, P = [], [], []
    for _ in range(n):
        b, a, p, nd = make_doc(rng)
        X.append(b); A.append(a); P.append(p)
    X = np.stack(X)
    Y = np.full_like(X, -100); Y[:, :-1] = X[:, 1:]
    return torch.tensor(X), torch.tensor(Y), A, torch.tensor(np.stack(P))


class Attn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, SEQ, 10_000.0)

    def forward(self, x, pos, cache=None):
        b, seq, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        hs, hd = self.n_heads, self.head_dim
        q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), pos)
        v = v.view(b, seq, hs, hd).transpose(1, 2)
        total = seq
        if cache is not None:
            xc, cpos = cache                      # cached inputs + their positions
            ck, cv, _ = self.qkv(xc).chunk(3, dim=-1)
            ck = self.rope(self.k_norm(ck.view(b, -1, hs, hd).transpose(1, 2)), cpos[0])
            cv = cv.view(b, -1, hs, hd).transpose(1, 2)
            k = torch.cat([k, ck], dim=2); v = torch.cat([v, cv], dim=2)
            total = k.shape[2]
        i = torch.arange(seq, device=x.device)[:, None]
        j = torch.arange(total, device=x.device)[None, :]
        if self.mode == "full":
            mask = j <= i
        else:
            mask = (j <= i) & (j >= (i - (WINDOW - 1)))
        if cache is not None:
            mask = mask | (j >= seq)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        if self.mode == "knn" and KNNTB and seq > WINDOW:
            sc = q @ k.transpose(-1, -2)                      # (b,h,seq,seq)
            outside = (j < i) & (j < (i - WINDOW + 1))
            sc_m = sc.masked_fill(~outside, float("-inf"))
            tb = min(KNNTB, sc.shape[-1])
            idx = sc_m.topk(tb, dim=-1).indices               # (b,h,seq,tb)
            s_sel = sc.gather(-1, idx)                        # (b,h,seq,tb)
            v_exp = v.unsqueeze(2).expand(-1, -1, seq, -1, -1)   # (b,h,seq,seq,hd)
            v_sel = torch.gather(v_exp, 3,
                                 idx.unsqueeze(-1).expand(-1, -1, -1, -1, v.shape[-1]))
            w = torch.softmax(s_sel, dim=-1).unsqueeze(-1)    # (b,h,seq,tb,1)
            y = y + (w * v_sel).sum(3)                        # (b,h,seq,hd)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class CacheRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.q, self.k, self.v = (nn.Linear(D, D, bias=False) for _ in range(3))
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.gamma = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, x, ck, cv, cpos, positions):
        b, seq, _ = x.shape
        hs, hd = self.n_heads, self.head_dim
        q = self.q_norm(self.q(x).view(b, seq, hs, hd).transpose(1, 2))
        k = (self.k(ck).view(b, -1, hs, hd) * self.gamma).transpose(1, 2)
        v = self.v(cv).view(b, -1, hs, hd).transpose(1, 2)
        mask = (cpos[:, None, :] < positions[None, :, None])[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, mode, use_cache):
        super().__init__()
        self.n1, self.n2, self.n3 = RMSNorm(D), RMSNorm(D), RMSNorm(D)
        self.attn = Attn(mode)
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())
        self.cache = None

    def forward(self, x, pos, cache=None):
        x = x + self.attn(self.n1(x), pos, cache)
        if self.cache is not None and cache is not None:
            ck, cv, cpos = cache
            x = x + self.cache(self.n3(x), ck, cv, cpos, pos)
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(mode, mode == "cache") for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids, cache=None):
        # cache built from embeddings of selected positions, projected per layer
        c = None
        if cache is not None:
            h, cpos = cache
            bidx = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(cpos)
            c = (h[bidx, cpos], cpos)
        x = self.emb(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)
        for blk in self.blocks:
            x = blk(x, pos, c)
        return F.linear(self.norm(x), self.emb.weight)


def rarity_table(path="/data/ornith-byte/corpus/train.txt"):
    """Static byte unigram from the training corpus: -log p(byte) is a novelty score."""
    import numpy as _np
    raw = _np.frombuffer(open(path, "rb").read(4 << 20), _np.uint8)
    counts = _np.bincount(raw, minlength=256).astype(_np.float64) + 1.0
    return -_np.log(counts / counts.sum())


RARITY = torch.tensor(rarity_table(), dtype=torch.float32)
KNNTB = 24


def build_cache(nll, budget=CACHE_B, exclude=WINDOW, ids=None, write="surprise"):
    if write == "rarity" and ids is not None:
        seq = ids.shape[1]
        score = RARITY.to(nll.device)[ids].float()
        allowed = torch.arange(seq, device=nll.device)[None, :] < (seq - exclude)
        score = score.masked_fill(~allowed, -1e9)
        idx = score.topk(min(budget, seq), dim=-1).indices
        return idx.sort(dim=-1).values, idx.sort(dim=-1).values
    seq = nll.shape[1]
    allowed = torch.arange(seq, device=nll.device)[None, :] < (seq - exclude)
    s = nll.masked_fill(~allowed, -1e9)
    idx = s.topk(budget, dim=-1).indices
    return idx, idx.sort(dim=-1).values


def layer_states(model, ids, layer=2):
    """Contextual hidden states at `layer`, detached, captured in the same no-grad
    forward that produces the surprise ranking (one pass, not two)."""
    store = {}
    h = model.blocks[layer].register_forward_hook(lambda m, i, o: store.__setitem__("x", o))
    with torch.no_grad():
        logits = model(ids)
    h.remove()
    return logits, store["x"].detach()


def answer_acc(logits, X, A):
    pred = logits.argmax(-1)
    cor = tot = 0
    for b, ans in enumerate(A):
        for p in ans:
            cor += int(pred[b, p - 1] == X[b, p]); tot += 1
    return cor / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "local", "cache", "knn"], required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write", choices=["surprise", "rarity", "oracle", "cosine"], default="surprise")
    ap.add_argument("--topb", type=int, default=24)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    global KNNTB
    KNNTB = a.topb
    model = LM(a.mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        print(f"  resumed from {a.resume} at step {ck['step']}", flush=True)
    t0 = time.time()
    for step in range(a.steps):
        X, Y, _, P = make_batch(rng, a.batch)
        X, Y, P = X.to(dev), Y.to(dev), P.to(dev)
        if a.mode == "cache":
            lg1, states = layer_states(model, X)
            nll = F.cross_entropy(lg1.reshape(-1, 260), Y.reshape(-1), ignore_index=-100,
                                  reduction="none").view(X.shape)
            if a.write == "oracle":
                cpos = P.sort(dim=-1).values
            else:
                _, cpos = build_cache(nll, ids=X, write=a.write)
            logits = model(X, (states, cpos))
        else:
            logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, 260), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, a.save)
        if step % 250 == 0:
            print(f"  [{a.mode}] step {step:4d} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(10):
            X, Y, A, P = make_batch(np.random.default_rng(999), 16)
            X, Y, P = X.to(dev), Y.to(dev), P.to(dev)
            if a.mode == "cache":
                lg1, states = layer_states(model, X)
                nll = F.cross_entropy(lg1.reshape(-1, 260), Y.reshape(-1), ignore_index=-100,
                                      reduction="none").view(X.shape)
                if a.write == "oracle":
                    cpos = P.sort(dim=-1).values
                else:
                    _, cpos = build_cache(nll, ids=X, write=a.write)
                out = model(X, (states, cpos))
            else:
                out = model(X)
            accs.append(answer_acc(out, X, A))
    print(json.dumps({"mode": a.mode, "write": a.write, "steps": a.steps, "acc": round(float(np.mean(accs)), 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
