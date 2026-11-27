"""X7 -- memory injection, measured on NATIVE symbols (corrects X5).

Base model frozen. Bank = layer-5 states from earlier windows only. For each
window, every position retrieves its top-4 bank slots by cosine; the 32 most
frequently retrieved slots become that window's memory set, injected as extra
K/V at layers 6 and 7 through learned projections.

Conditions on held-out val windows, scored per position (paired):
  base     no memory
  learned  retrieved memory
  random   32 random slots from the same bank pool

Reported: mean CE per condition, paired deltas vs base with standard error, and
the learned gate values. A delta smaller than ~2 SE is not a result.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from e0_trained_keys import load_model  # noqa: E402
from x5_inject import attn_with_memory  # noqa: E402

TR, VA = "/data/ornith-byte/targets/train-full", "/data/ornith-byte/targets/val-full"
N_TR, N_VA, SEQ = 160, 32, 1024
BANK_WIN, BANK_SLOTS, TOPK = 8, 512, 4
LAYERS = (6, 7)
import os
STEPS = int(os.environ.get('STEPS', 600))
LR = float(os.environ.get('LR', 1e-3))
GATE0 = float(os.environ.get('GATE0', -2.0))
MEM = int(os.environ.get('MEM', 32))


def load_windows(path, n):
    ds = TargetDataset(path, seq_len=SEQ)
    S, N = [], []
    for i in range(min(n, len(ds))):
        s, t, nx, d = ds[i]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(nx))
    return torch.stack(S), torch.stack(N)


def states_for(model, S, dev):
    out, store = [], {}
    h = model.blocks[5].register_forward_hook(
        lambda m, i, o: store.__setitem__("z", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        for i in range(len(S)):
            store.clear()
            model(S[i:i + 1].to(dev))
            out.append(store["z"][0].half().cpu())
    h.remove()
    return out                                  # list of (SEQ, d) fp16


def memory_sets(states, topk=TOPK, mem=MEM, bank=BANK_SLOTS, seed=0):
    """For each window j>0: the union of top-k retrieved slots, and a random set."""
    rng = np.random.default_rng(seed)
    det, rnd = [], []
    for j in range(len(states)):
        pool = torch.cat(states[max(0, j - BANK_WIN):j]).float() if j else states[0].float()
        if len(pool) > bank:
            pool = pool[torch.randperm(len(pool))[:bank]]
        q = F.normalize(states[j].float(), dim=-1)
        sim = q @ F.normalize(pool, dim=-1).T
        top = sim.topk(topk, dim=-1).indices.reshape(-1)
        uniq, counts = torch.unique(top, return_counts=True)
        pick = uniq[counts.argsort(descending=True)[:mem]]
        det.append(pool[pick])
        rnd.append(pool[torch.randperm(len(pool))[:mem]])
    return det, rnd


class Inj(torch.nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.wk = torch.nn.ParameterDict({str(L): torch.nn.Parameter(torch.randn(d, d) * 0.02) for L in layers})
        self.wv = torch.nn.ParameterDict({str(L): torch.nn.Parameter(torch.randn(d, d) * 0.02) for L in layers})
        self.gate = torch.nn.ParameterDict({str(L): torch.nn.Parameter(torch.full((), GATE0)) for L in layers})
        self.layers = layers

    def kv(self, L, mem):                       # mem: (1, M, d)
        nh, hd = 9, 64
        k = (mem @ self.wk[str(L)]).view(1, mem.shape[1], nh, hd).transpose(1, 2)
        v = (mem @ self.wv[str(L)]).view(1, mem.shape[1], nh, hd).transpose(1, 2)
        g = torch.sigmoid(self.gate[str(L)])
        return k * g, v * g


def forward(model, inj, ids, mem=None):
    x = model.emb(ids)
    pos = torch.arange(ids.shape[1], device=ids.device)
    for L, block in enumerate(model.blocks):
        h = block.n1(x)
        mk = mv = None
        if mem is not None and L in inj.layers:
            mk, mv = inj.kv(L, mem)
        x = x + attn_with_memory(block, h, pos, mk, mv)
        x = x + block.mlp(block.n2(x))
    return F.linear(model.norm(x), model.emb.weight)


def nlls(logits, targets):
    lp = F.log_softmax(logits.float(), -1)
    return -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model().to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    Str, Ntr = load_windows(TR, N_TR)
    Sva, Nva = load_windows(VA, N_VA)
    Ztr, Zva = states_for(model, Str, dev), states_for(model, Sva, dev)
    Mtr, _ = memory_sets(Ztr)
    Mva_det, Mva_rnd = memory_sets(Zva)
    print(f"train {Str.shape}  val {Sva.shape}  memory {Mtr[1].shape}")

    inj = Inj(576, LAYERS).to(dev)
    opt = torch.optim.AdamW(inj.parameters(), lr=LR)
    tr_ids, tr_tgt = Str.to(dev), Ntr.to(dev)
    for step in range(STEPS):
        j = int(torch.randint(1, N_TR, (1,)))
        lg = forward(model, inj, tr_ids[j:j + 1], Mtr[j][None].to(dev))
        loss = nlls(lg, tr_tgt[j:j + 1]).mean()   # nexts are already aligned
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0:
            print(f"  step {step:4d} loss {loss.item():.4f} "
                  f"gates {[round(float(torch.sigmoid(inj.gate[str(L)])),3) for L in LAYERS]}")

    print("\nheld-out val windows, per-position NLL (paired):")
    with torch.no_grad():
        store = {}
        for cond in ("base", "learned", "random"):
            per = []
            for j in range(1, N_VA):
                mem = None if cond == "base" else (
                    Mva_det[j] if cond == "learned" else Mva_rnd[j])[None].to(dev)
                lg = forward(model, inj, Sva[j:j + 1].to(dev), mem)
                per.append(nlls(lg, Nva[j:j + 1].to(dev))[0].cpu())
            store[cond] = torch.cat(per).numpy()
    base = store["base"]
    for cond in ("learned", "random"):
        d = store[cond] - base
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"  {cond:8s} CE {store[cond].mean():.4f}  vs base {base.mean():.4f}  "
              f"delta {d.mean():+.5f} +- {se:.5f}  ({d.mean()/max(se,1e-9):+.1f} sigma)")
    d = store["learned"] - store["random"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"  learned vs random: {d.mean():+.5f} +- {se:.5f} ({d.mean()/max(se,1e-9):+.1f} sigma)")
    print(f"  gates {[round(float(torch.sigmoid(inj.gate[str(L)])),3) for L in LAYERS]}")


if __name__ == "__main__":
    main()
