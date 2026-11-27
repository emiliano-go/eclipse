"""X5 -- train a memory-injection head: retrieved states -> extra K/V.

Base model frozen. For each position, the bank returns the top-4 past states
(cosine on layer-5 states, only from chunks older than the current one). Two
learned projections turn those 576-d states into 4 extra keys/values inside
attention at layers 6 and 7. Masking keeps causality: the sequence part is
causal, the 4 memory slots are visible to every position.

Conditions on held-out chunks:
  base      no memory
  learned   retrieved memory, trained projections
  random    same projections, randomly chosen bank slots (control)

Run: /data/ornith-byte/venv/bin/python experiments/x5_inject.py
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import load_model as load_student  # noqa: E402

CORPUS = "/data/ornith-byte/corpus/train.txt"
VAL = "/data/ornith-byte/corpus/val.txt"
CHUNK, N_TRAIN, N_VAL = 1024, 96, 24
BANK_CHUNKS, BANK_SIZE, TOPK = 8, 256, 4
LAYERS = (6, 7)
STEPS, LR, BATCH = 900, 3e-3, 1


def get_states(model, data, dev):
    ids = torch.tensor(list(data), dtype=torch.long)
    out = []
    handle = None
    store = {}

    def hook(mod, inp, o):
        store["z"] = o[0] if isinstance(o, tuple) else o

    handle = model.blocks[5].register_forward_hook(hook)
    with torch.no_grad():
        for s in range(0, len(ids) - CHUNK + 1, CHUNK):
            store.clear()
            model(ids[s:s + CHUNK][None].to(dev))
            out.append(store["z"][0].float().cpu())
    handle.remove()
    return torch.stack(out)


def build_index(states):
    """Per chunk: bank states (BANK_SIZE, d) and per-position top-4 indices."""
    n = states.shape[0]
    banks, tops = [], []
    for j in range(n):
        lo = max(0, j - BANK_CHUNKS)
        pool = states[lo:j].reshape(-1, states.shape[-1]) if j > lo else states[:1].reshape(-1, states.shape[-1])
        idx = torch.randint(0, pool.shape[0], (BANK_SIZE,))
        bank = pool[idx]
        q = F.normalize(states[j], dim=-1)
        b = F.normalize(bank, dim=-1)
        sim = q @ b.T
        top = sim.topk(TOPK, dim=-1).indices
        banks.append(bank)
        tops.append(top)
    return torch.stack(banks), torch.stack(tops)


def attn_with_memory(block, x, positions, mem_k, mem_v):
    a = block.attn
    b, seq, _ = x.shape
    q, k, v = a.qkv(x).chunk(3, dim=-1)
    q = q.view(b, seq, a.n_heads, a.head_dim).transpose(1, 2)
    k = k.view(b, seq, a.n_heads, a.head_dim).transpose(1, 2)
    v = v.view(b, seq, a.n_heads, a.head_dim).transpose(1, 2)
    q = a.rope(a.q_norm(q), positions)
    k = a.rope(a.k_norm(k), positions)
    if mem_k is not None:
        m = mem_k.shape[2]  # (b, heads, topk, head_dim)
        k = torch.cat([k, mem_k], dim=2)
        v = torch.cat([v, mem_v], dim=2)
        mask = torch.zeros(seq, seq + m, dtype=torch.bool, device=x.device)
        mask[:, :seq] = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=x.device))
        mask[:, seq:] = True
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.transpose(1, 2).reshape(b, seq, -1)
    return a.out(y)


class Injector(torch.nn.Module):
    def __init__(self, d, layers, topk):
        super().__init__()
        self.wk = torch.nn.ParameterDict(
            {str(L): torch.nn.Parameter(torch.randn(d, d) * 0.02) for L in layers})
        self.wv = torch.nn.ParameterDict(
            {str(L): torch.nn.Parameter(torch.randn(d, d) * 0.02) for L in layers})
        self.gate = torch.nn.ParameterDict(
            {str(L): torch.nn.Parameter(torch.zeros(())) for L in layers})
        self.layers = layers
        self.topk = topk

    def mem(self, L, bank_vecs):
        """bank_vecs: (b, topk, d) -> (b, heads, topk, head_dim) added keys/values."""
        k = bank_vecs @ self.wk[str(L)]
        v = bank_vecs @ self.wv[str(L)]
        k = k.view(k.shape[0], k.shape[1], 9, 64).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], 9, 64).transpose(1, 2)
        g = torch.sigmoid(self.gate[str(L)])
        return k * g, v * g


def forward_with_memory(model, inj, ids, bank, top, use_memory="learned"):
    x = model.emb(ids)
    positions = torch.arange(ids.shape[1], device=ids.device)
    bank_vecs = None
    if use_memory is not None:
        sel = top if use_memory == "learned" else torch.randint_like(top, 0, bank.shape[0])
        bank_vecs = bank[sel]                             # (b, seq, topk, d)
    for L, block in enumerate(model.blocks):
        h = block.n1(x)
        if L in inj.layers and bank_vecs is not None:
            # bank vectors for this layer: use the mean over the sequence window
            bv = bank_vecs.mean(1)
            mk, mv = inj.mem(L, bv)
            mem_out_attn = attn_with_memory(block, h, positions, mk, mv)
            x = x + mem_out_attn
        else:
            mem_out_attn = attn_with_memory(block, h, positions, None, None)
            x = x + mem_out_attn
        x = x + block.mlp(block.n2(x))
    logits = F.linear(model.norm(x), model.emb.weight)
    return logits


def loss_on(logits, ids):
    return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_student().to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tr = open(CORPUS, "rb").read()[: CHUNK * N_TRAIN]
    va = open(VAL, "rb").read()[: CHUNK * N_VAL]
    t0 = time.time()
    Str = get_states(model, tr, dev)
    Sva = get_states(model, va, dev)
    Btr, Ttr = build_index(Str)
    Bva, Tva = build_index(Sva)
    print(f"states train {tuple(Str.shape)} val {tuple(Sva.shape)} ({time.time()-t0:.0f}s)")

    inj = Injector(Str.shape[-1], LAYERS, TOPK).to(dev)
    opt = torch.optim.AdamW(inj.parameters(), lr=LR)
    tr_ids = torch.tensor(list(tr), dtype=torch.long).view(N_TRAIN, CHUNK).to(dev)
    va_ids = torch.tensor(list(va), dtype=torch.long).view(N_VAL, CHUNK).to(dev)

    for step in range(STEPS):
        j = int(torch.randint(0, N_TRAIN, (1,)))
        logits = forward_with_memory(model, inj, tr_ids[j:j + 1], Btr[j].to(dev),
                                     Ttr[j:j + 1].to(dev), "learned")
        loss = loss_on(logits, tr_ids[j:j + 1])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0:
            print(f"  step {step:4d} train loss {loss.item():.4f} "
                  f"gates {[round(float(torch.sigmoid(inj.gate[str(L)])),3) for L in LAYERS]}")

    print("\nheld-out (per-chunk byte CE):")
    res = {}
    for cond in (None, "learned", "random"):
        ls = []
        with torch.no_grad():
            for j in range(N_VAL):
                lg = forward_with_memory(model, inj, va_ids[j:j + 1], Bva[j].to(dev),
                                         Tva[j:j + 1].to(dev), cond)
                ls.append(float(loss_on(lg, va_ids[j:j + 1])))
        res[cond] = float(np.mean(ls))
        name = "base (no memory)" if cond is None else cond
        print(f"  {name:16s} {res[cond]:.4f}")
    mem = res["learned"] - res[None]
    rnd = res["random"] - res[None]
    print(f"\nlearned vs base {mem:+.4f} nats/byte | random vs base {rnd:+.4f} | "
          f"retrieval-specific gain {mem - rnd:+.4f}")


if __name__ == "__main__":
    main()
