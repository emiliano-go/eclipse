"""X6 -- redo the key measurement in the model's NATIVE input format.

Discovery: TargetDataset symbols are bytes with EOT (256) inserted at every
teacher-token boundary, and BOS (257) at window start. Feeding raw bytes puts
the model out of distribution (4.07 nats vs its own 0.33), which invalidated
every earlier measurement of model behaviour (retrieval keys were computed on
OOD states, and the X5 injection control was meaningless).

Here: states from native symbol windows; retrieval cosine vs |det|; labels are
next-symbol matches. Bank slots come from earlier windows only.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from e0_trained_keys import load_model  # noqa: E402

TARGETS = "/data/ornith-byte/targets/val-full"
N_WIN, SEQ, R = 40, 1024, 64
N_Q, MAX_SLOTS = 200, 4096


def cos_np(z, t, s):
    return (z[s] @ z[t]) / (np.linalg.norm(z[s], axis=1) * np.linalg.norm(z[t]) + 1e-12)


def det_np(z, t, s):
    def ob(a, b):
        a = a / (np.linalg.norm(a) + 1e-12)
        w = b - (b @ a) * a
        return a, w / (np.linalg.norm(w) + 1e-12)
    qa, qb = ob(z[t - 1], z[t]); U = np.stack([qa, qb], 1)
    A, B = z[s - 1], z[s]
    a1 = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    w = B - (B * a1).sum(1, keepdims=True) * a1
    a2 = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)
    return np.abs(np.linalg.det(np.einsum("di,ndj->nij", U, np.stack([a1, a2], -1))))


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score); r = np.empty_like(order, float); r[order] = np.arange(len(score))
    return float((r[label].mean() - (len(pos) - 1) / 2) / len(neg))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = TargetDataset(TARGETS, seq_len=SEQ)
    model = load_model().to(dev).eval()
    syms, nexts = [], []
    for i in range(N_WIN):
        s, t, n, d = ds[i]
        syms.append(torch.as_tensor(s)); nexts.append(torch.as_tensor(n))
    S = torch.stack(syms)                    # (N_WIN, SEQ)
    N = torch.stack(nexts)                   # (N_WIN, SEQ)
    with torch.no_grad():
        lg = model(S.to(dev))
        ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]),
                             N[:, :-1].to(dev).reshape(-1)).item()
        top1 = (lg[:, :-1].argmax(-1) == N[:, :-1].to(dev)).float().mean().item()
    print(f"native input: CE {ce:.4f} nats ({ce/0.6931:.3f} bpb)  top1 {top1:.3f}")
    Z = []
    store = {}
    h = model.blocks[5].register_forward_hook(lambda m, i, o: store.__setitem__("z", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        for i in range(N_WIN):
            store.clear(); model(S[i:i + 1].to(dev)); Z.append(store["z"][0].float().cpu())
    h.remove()
    Z = torch.stack(Z).numpy()
    Zn = (Z.reshape(-1, Z.shape[-1]))
    split = N_WIN // 2
    mu = Zn[: split * SEQ].mean(0, keepdims=True)
    u, s_, vh = np.linalg.svd(Zn[: split * SEQ] - mu, full_matrices=False)
    P = vh[:R].T
    zr = (Zn - mu) @ P
    zr /= np.linalg.norm(zr, axis=1, keepdims=True) + 1e-9
    nn = N.reshape(-1).numpy()
    rng = np.random.default_rng(0)
    for label_k in (1, 4):
        key = np.zeros(len(nn) - label_k + 1, dtype=np.int64)
        for j in range(label_k):
            key = key * 300 + nn[j:j + len(nn) - label_k + 1]
        ac, ad, tc, td, base = [], [], [], [], []
        for _ in range(N_Q):
            w = int(rng.integers(split, N_WIN))
            t = w * SEQ + int(rng.integers(2, SEQ - 8))
            slots = np.arange(16, split * SEQ)
            if len(slots) > MAX_SLOTS:
                slots = np.sort(rng.choice(slots, MAX_SLOTS, replace=False))
            m = key[slots] == key[t]
            if m.sum() == 0:
                continue
            sc, sd = cos_np(zr, t, slots), det_np(zr, t, slots)
            ac.append(auc(sc, m)); ad.append(auc(sd, m))
            tc.append(m[np.argmax(sc)]); td.append(m[np.argmax(sd)]); base.append(m.mean())
        print(f"next{label_k}: AUC cos {np.nanmean(ac):.3f} | det {np.nanmean(ad):.3f}   "
              f"top1 cos {np.mean(tc):.3f} | det {np.mean(td):.3f}   base {np.mean(base):.5f}  n={len(ac)}")


if __name__ == "__main__":
    main()
