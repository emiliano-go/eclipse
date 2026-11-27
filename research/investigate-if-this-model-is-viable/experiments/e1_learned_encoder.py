"""E1: does the Plucker key survive when the encoder is TRAINED for it?

E0 used a PCA-fitted reducer, which favours cosine because next-token training
makes states good content keys. Fair test, both directions:

  W_cos  contrastive (cosine) encoder trained on continuation matches
  W_geo  same data, same loss shape, but similarity = |det| of pair subspaces
         -- an encoder optimised FOR the geometric key

Each encoder is then scored both ways on held-out text.
Run: /data/ornith-byte/venv/bin/python experiments/e1_learned_encoder.py
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import MIN_GAP, R, hidden_states, load_model  # noqa: E402
from e0b_diagnose import keys  # noqa: E402

TRAIN = "/data/ornith-byte/corpus/train.txt"
VAL = "/data/ornith-byte/corpus/val.txt"
N_TRAIN, N_VAL = 131072, 16384
B, K_NEG, STEPS, LR, TEMP = 64, 8, 2000, 1e-3, 0.1
LABEL = 4


def orth_t(u, v):
    a = u / (u.norm(dim=-1, keepdim=True) + 1e-9)
    w = v - (v * a).sum(-1, keepdim=True) * a
    return a, w / (w.norm(dim=-1, keepdim=True) + 1e-9)


def sim_det(qp, kp):
    """qp: (m,2,dim) query pairs. kp: (m,S,2,dim) candidate pairs. -> (m,S)"""
    qa, qb = orth_t(qp[:, 0], qp[:, 1])
    ka, kb = orth_t(kp[..., 0, :], kp[..., 1, :])
    U = torch.stack([qa, qb], -1)            # (m,dim,2)
    V = torch.stack([ka, kb], -1)            # (m,S,dim,2)
    return torch.einsum("mdi,msdj->msij", U, V).det().abs()


def det_np(zr, t, slots):
    def ob(a, b):
        a = a / (np.linalg.norm(a) + 1e-12)
        w = b - (b @ a) * a
        return a, w / (np.linalg.norm(w) + 1e-12)
    qa, qb = ob(zr[t - 1], zr[t])
    U = np.stack([qa, qb], 1)                 # dim x 2
    A, Bm = zr[slots - 1], zr[slots]
    a1 = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    w = Bm - (Bm * a1).sum(1, keepdims=True) * a1
    a2 = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)
    V = np.stack([a1, a2], -1)                # n x dim x 2
    return np.abs(np.linalg.det(np.einsum("di,ndj->nij", U, V)))


def cos_np(zr, t, slots):
    return (zr[slots] @ zr[t]) / (np.linalg.norm(zr[slots], axis=1)
                                  * np.linalg.norm(zr[t]) + 1e-12)


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(score))
    return float((ranks[label].mean() - (len(pos) - 1) / 2) / len(neg))


def sample(states_len, zkeys, rng, n):
    qs, ps, ns = [], [], []
    for _ in range(n):
        t = int(rng.integers(MIN_GAP + 1, states_len - 8))
        cand = np.arange(0, t - MIN_GAP)
        if len(cand) < 100:
            continue
        pos = cand[zkeys[cand] == zkeys[t]]
        if len(pos) == 0:
            continue
        picks = rng.choice(cand, min(len(cand), K_NEG * 4), replace=False)
        neg = picks[zkeys[picks] != zkeys[t]][:K_NEG]
        if len(neg) < K_NEG:
            continue
        qs.append(t); ps.append(int(rng.choice(pos))); ns.append(neg)
    return np.array(qs), np.array(ps), np.array(ns)


def train(states, zkeys, mode, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    zt = torch.tensor(states, dtype=torch.float32)
    W = torch.nn.Linear(zt.shape[1], R, bias=False)
    torch.nn.init.orthogonal_(W.weight)
    opt = torch.optim.AdamW(W.parameters(), lr=LR, weight_decay=0.01)
    t0 = time.time()
    for step in range(STEPS):
        q, p, n = sample(len(states), zkeys, rng, B)
        if len(q) < 8:
            continue
        idx = torch.tensor(np.stack([q, p], 1).tolist())
        neg = torch.tensor(n, dtype=torch.long)
        if mode == "cos":
            zq = W(zt[idx[:, 0]])                                  # (m,R)
            zk = W(zt[torch.cat([idx[:, 1:2], neg], 1)])           # (m,S,R)
            logits = torch.einsum("md,msd->ms", F.normalize(zq, dim=-1),
                                  F.normalize(zk, dim=-1))
        else:
            qp = torch.stack([W(zt[idx[:, 0] - 1]), W(zt[idx[:, 0]])], 1)
            allidx = torch.cat([idx[:, 1:2], neg], 1)              # (m,S)
            kp = torch.stack([W(zt[torch.clamp(allidx - 1, min=0)]),
                              W(zt[allidx])], 2)                   # (m,S,2,R)
            logits = sim_det(qp, kp)
        loss = F.cross_entropy(logits / TEMP, torch.zeros(len(logits), dtype=torch.long))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"  [{mode}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
    return W


def evaluate(zr, val_keys, n_queries=200, seed=1):
    rng = np.random.default_rng(seed)
    ac, ad, tc, td = [], [], [], []
    n_val = len(zr)
    for _ in range(n_queries):
        t = int(rng.integers(MIN_GAP + 2, n_val - 8))
        slots = np.arange(0, t - MIN_GAP)
        if len(slots) < 100:
            continue
        if len(slots) > 4096:
            slots = np.sort(rng.choice(slots, 4096, replace=False))
        match = val_keys[slots] == val_keys[t]
        if match.sum() == 0:
            continue
        sc, sd = cos_np(zr, t, slots), det_np(zr, t, slots)
        ac.append(auc(sc, match)); ad.append(auc(sd, match))
        tc.append(match[np.argmax(sc)]); td.append(match[np.argmax(sd)])
    return (float(np.nanmean(ac)), float(np.nanmean(ad)),
            float(np.mean(tc)), float(np.mean(td)), len(ac))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = open(TRAIN, "rb").read()[:N_TRAIN]
    va = open(VAL, "rb").read()[:N_VAL]
    tr_arr = np.frombuffer(tr, dtype=np.uint8)
    va_arr = np.frombuffer(va, dtype=np.uint8)
    model = load_model().to(device)
    Ztr = hidden_states(model, torch.tensor(list(tr)), device, layers=(5,))[5]
    Zva = hidden_states(model, torch.tensor(list(va)), device, layers=(5,))[5]
    tr_keys = keys(tr_arr, LABEL)
    val_keys = keys(va_arr, LABEL)
    print(f"train {Ztr.shape}  val {Zva.shape}  device {device}")

    Ztr_c = Ztr - Ztr.mean(0, keepdims=True)
    _, _, vh = np.linalg.svd(Ztr_c, full_matrices=False)
    P = torch.tensor(vh[:R].T.copy(), dtype=torch.float32)
    W_cos = train(Ztr, tr_keys, "cos")
    W_geo = train(Ztr, tr_keys, "geo")

    with torch.no_grad():
        zt = torch.tensor(Zva, dtype=torch.float32)
        variants = {
            "PCA-64": (zt @ P).numpy(),
            "W_cos": W_cos(zt).numpy(),
            "W_geo": W_geo(zt).numpy(),
        }
    print("\nencoder    AUC_cos  AUC_det  top1_cos  top1_det  queries")
    for name, zr in variants.items():
        ac, ad, tc, td, n = evaluate(zr, val_keys)
        print(f"{name:9s}  {ac:.3f}    {ad:.3f}    {tc:.3f}     {td:.3f}     {n}")
    np.savez("experiments/e1_encoders.npz",
             W_cos=W_cos.weight.detach().numpy(),
             W_geo=W_geo.weight.detach().numpy())


if __name__ == "__main__":
    main()
