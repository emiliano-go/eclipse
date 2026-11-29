"""Is depth useful if it is trained instead of bolted on?

The inference-time loop failed hard (0.3343 -> 5.2294 -> NaN nats) because the
checkpoint had only ever seen one pass. This trains a small recurrent
controller instead, run 1 to 4 times per byte with the iteration count drawn at
random on every step, so one set of weights is asked to be stable and useful at
any depth. Every iteration carries a scaled residual, which is the specific
lesson from the earlier failure: an unscaled loop diverged by the second pass.

The decision it is asked to make is the one the hand-built gate could not: how
much to trust a retrieved byte. Its ceiling is the retrieval's own information,
so the comparison is against the five-parameter Bayes gate and a constant, not
against the frozen model.

Everything it sees is causal: base log-probs at the position, the stored byte's
identity, backward match extent, distance, slot count and whether the
occurrences agreed. Nothing reads stream[p+1] except the loss.
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402
from retriever import SeedIndex, candidates  # noqa: E402

VOCAB = 260
FAR = 192
MIN_BACK = 4
FEATS = 4


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        if any(int(b) == 257 for b in row[1:]):
            cur.extend(int(b) for b in row)
            runs.append(cur)
            cur = []
        else:
            cur.extend(int(b) for b in row)
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def collect(stream, model):
    """One pass, copy disabled; every retrieval decision recorded with features."""
    idx = SeedIndex()
    loop = FastLoop(model, 1, use_graph=True)
    out = {k: [] for k in ("p", "tgt", "stored", "back", "dist", "slots", "agree", "lp")}
    t0 = time.perf_counter()
    n = len(stream) - 1
    for p in range(n):
        lp = loop.step([int(stream[p])], copy_on=False)
        cs = candidates(stream, p, idx, far=FAR, hops=0, limit=32, min_back=MIN_BACK)
        if cs:
            top = cs[0]
            stored = int(stream[top["q"] + 1])
            out["p"].append(p)
            out["tgt"].append(int(stream[p + 1]))
            out["stored"].append(stored)
            out["back"].append(min(int(top["back"]), 32))
            out["dist"].append(int(top["dist"]))
            out["slots"].append(len(cs))
            out["agree"].append(1 if len({int(stream[c["q"] + 1]) for c in cs}) == 1 else 0)
            out["lp"].append(lp[0].detach().float().cpu().numpy())
        idx.add_at(stream, p)
    wall = time.perf_counter() - t0
    return out, wall


def tensors(d, half):
    p = np.array(d["p"])
    lo, hi = (0, len(p) // 2) if half == 0 else (len(p) // 2, len(p))
    sel = np.arange(len(p))[lo:hi]
    lp = np.stack([d["lp"][i] for i in sel]).astype(np.float32)
    tgt = np.array([d["tgt"][i] for i in sel], dtype=np.int64)
    stored = np.array([d["stored"][i] for i in sel], dtype=np.int64)
    back = np.array([d["back"][i] for i in sel], dtype=np.float32)
    dist = np.array([d["dist"][i] for i in sel], dtype=np.float32)
    slots = np.array([d["slots"][i] for i in sel], dtype=np.float32)
    agree = np.array([d["agree"][i] for i in sel], dtype=np.float32)
    feats = np.stack([back / 32.0, np.log10(dist) / 6.0, slots / 4.0, agree], axis=1)
    return lp, feats, tgt, stored


def ce_of(lp, tgt, stored, gate):
    """Cross-entropy of the mixture, exact in log space."""
    ar = torch.arange(lp.shape[0], device=lp.device)
    lp_t = lp[ar, tgt]
    g = gate.clamp(1e-4, 1.0 - 1e-4)
    hit = -torch.logaddexp(torch.log1p(-g) + lp_t, torch.log(g))
    miss = -(torch.log1p(-g) + lp_t)
    return torch.where(stored == tgt, hit, miss)


def fit_logistic(feats, tgt, stored):
    """Five-parameter reliability model: P(the stored byte is right | features)."""
    X = np.concatenate([np.ones((len(feats), 1), np.float32), feats], axis=1)
    y = (stored == tgt).astype(np.float32)
    w = np.zeros(X.shape[1], np.float32)
    for _ in range(3000):
        pr = 1.0 / (1.0 + np.exp(-X @ w))
        w -= 0.5 * X.T @ (pr - y) / len(y)
    return w


class Refiner(nn.Module):
    """Recurrent controller: the same block applied k times, scaled residual."""

    def __init__(self, d=128):
        super().__init__()
        self.inp = nn.Linear(VOCAB + FEATS + VOCAB, d)
        self.ln = nn.LayerNorm(d)
        self.blk = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Linear(d, 1)

    def forward(self, lp, feats, onehot, k):
        h = self.inp(torch.cat([lp, feats, onehot], dim=1))
        for _ in range(k):
            h = h + 0.1 * self.blk(self.ln(h))
        return torch.sigmoid(self.out(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    stream = longest_document()[: a.total]
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    d, wall = collect(stream, model)
    print(json.dumps({"stage": "collect", "stream": len(stream),
                      "hits": len(d["p"]),
                      "share": round(len(d["p"]) / max(1, len(stream) - 1), 4),
                      "seconds": round(wall, 1)}), flush=True)

    dev = "cuda"
    lp_tr, f_tr, t_tr, s_tr = tensors(d, 0)
    lp_te, f_te, t_te, s_te = tensors(d, 1)
    L = lambda x: torch.tensor(x, device=dev)
    lp_tr, f_tr, t_tr, s_tr = L(lp_tr), L(f_tr), L(t_tr), L(s_tr)
    lp_te, f_te, t_te, s_te = L(lp_te), L(f_te), L(t_te), L(s_te)

    base_te = float((-lp_te[torch.arange(len(t_te), device=dev), t_te]).mean())
    const = torch.full((len(t_te),), 0.90, device=dev)
    ce_const = float(ce_of(lp_te, t_te, s_te, const).mean())

    w = fit_logistic(f_tr.cpu().numpy(), t_tr.cpu().numpy(), s_tr.cpu().numpy())
    Xw = torch.tensor(np.concatenate(
        [np.ones((len(f_te), 1), np.float32), f_te.cpu().numpy()], axis=1), device=dev)
    arel = torch.sigmoid(Xw @ torch.tensor(w, device=dev))
    ar = torch.arange(len(t_te), device=dev)
    p_b = lp_te[ar, s_te].exp()
    g_bayes = ((arel - p_b) / (1.0 - p_b).clamp_min(1e-3)).clamp(0.0, 0.98)
    ce_bayes = float(ce_of(lp_te, t_te, s_te, g_bayes).mean())

    def onehot(s):
        o = torch.zeros((len(s), VOCAB), device=dev)
        o[torch.arange(len(s), device=dev), s] = 1.0
        return o

    oh_tr, oh_te = onehot(s_tr), onehot(s_te)
    ref = Refiner().to(dev)
    opt = torch.optim.AdamW(ref.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    batch = 512
    for step in range(a.steps):
        i = torch.tensor(rng.integers(0, len(t_tr), batch), device=dev)
        k = int(rng.integers(1, 5))
        g = ref(lp_tr[i], f_tr[i], oh_tr[i], k)
        loss = ce_of(lp_tr[i], t_tr[i], s_tr[i], g).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        opt.step()
    train_s = time.perf_counter() - t0

    rows = {"base": base_te, "const_0.90": ce_const, "bayes_5param": ce_bayes}
    with torch.no_grad():
        for k in (1, 2, 4, 8):
            g = ref(lp_te, f_te, oh_te, k)
            rows[f"refiner_k{k}"] = float(ce_of(lp_te, t_te, s_te, g).mean())
            rows[f"refiner_k{k}_mean_g"] = round(float(g.mean()), 3)

    res = {
        "stage": "refiner",
        "stream": len(stream),
        "positions": int(len(t_te)),
        "train_seconds": round(train_s, 1),
        "params": sum(p.numel() for p in ref.parameters()),
        "logistic_w": [round(float(x), 3) for x in w],
        "ce": {k: round(v, 4) for k, v in rows.items() if not k.endswith("mean_g")},
        "mean_gate": {k: v for k, v in rows.items() if k.endswith("mean_g")},
    }
    best = min((v, k) for k, v in rows.items() if k.startswith(("const", "bayes", "refiner_k")) and not k.endswith("mean_g"))
    res["best"] = {"arm": best[1], "ce": round(best[0], 4)}
    res["reads"] = ("depth only helps if a trained loop beats the five-parameter "
                    "gate; a recurrent controller that cannot beat it means the "
                    "retrieval carries no usable ordering for extra iterations")
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
