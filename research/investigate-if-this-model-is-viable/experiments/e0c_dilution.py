"""E0c: is |det| losing because it MULTIPLIES a strong signal by a weak one?

If the pair key is cos(current) * cos(previous), and the previous-state factor
is individually much weaker, the product's ranking is dominated by the weak
factor. Controls:
  cos_t      = cos(z_t, z_i)                 strong single signal
  cos_prev   = cos(z_{t-1}, z_{i-1})         weak single signal
  product    = cos_t * cos_prev              dilution test
  cos2       = cos_t ** 2                    monotone control (must equal cos_t AUC)
  orth_det   = |det| on orthonormal columns
  rerank     = cosine top-K shortlist, reordered by orth_det
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import (CORPUS, MIN_GAP, N_BYTES, R, hidden_states,
                             load_model, reduce_pca)
from e0b_diagnose import orth_basis, keys  # noqa: E402


def cos_rows(a, b):
    return (b @ a) / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-12)


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(score))
    return float((ranks[label].mean() - (len(pos) - 1) / 2) / len(neg))


def orth_det(zr, t, slots):
    ua, ub, _ = orth_basis(zr[t - 1], zr[t])
    U = np.stack([ua, ub], 1)
    A, B = zr[slots - 1], zr[slots]
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    bn = B - (B * an).sum(1, keepdims=True) * an
    bn /= np.linalg.norm(bn, axis=1, keepdims=True) + 1e-12
    V = np.stack([an, bn], -1)
    g = np.einsum("ri,nrj->nij", U, V)
    return np.abs(np.linalg.det(g))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:N_BYTES]
    arr = np.frombuffer(data, dtype=np.uint8)
    model = load_model().to(device)
    z = hidden_states(model, torch.tensor(list(data)), device, layers=(5,))[5]
    zr = reduce_pca(z, R)
    rng = np.random.default_rng(0)

    names = ("cos_t", "cos_prev", "product", "cos2", "orth_det")
    acc = {k: [] for k in names}
    rerank_hit, cos_hit, n = [], [], 0
    for _ in range(300):
        t = int(rng.integers(MIN_GAP + 1, len(data) - 32))
        slots = np.arange(0, t - MIN_GAP)
        if len(slots) < 100:
            continue
        if len(slots) > 4096:
            slots = np.sort(rng.choice(slots, 4096, replace=False))
        kk = keys(arr, 4)
        match = kk[slots] == kk[t]
        if match.sum() == 0:
            continue
        c_t = cos_rows(zr[t], zr[slots])
        c_p = cos_rows(zr[t - 1], zr[slots - 1])
        g = orth_det(zr, t, slots)
        acc["cos_t"].append(auc(c_t, match))
        acc["cos_prev"].append(auc(c_p, match))
        acc["product"].append(auc(c_t * c_p, match))
        acc["cos2"].append(auc(c_t ** 2, match))
        acc["orth_det"].append(auc(g, match))
        top = np.argsort(c_t)[::-1][:64]
        rerank_hit.append(match[top[np.argmax(g[top])]])
        cos_hit.append(match[top[0]])
        n += 1

    print(f"queries={n}")
    print("scorer      AUC")
    for k in names:
        print(f"  {k:9s} {np.nanmean(acc[k]):.3f}")
    print(f"\ntop-1 within a cosine top-64 shortlist: cosine={np.mean(cos_hit):.3f} "
          f"vs geometry-reranked={np.mean(rerank_hit):.3f}")


if __name__ == "__main__":
    main()
