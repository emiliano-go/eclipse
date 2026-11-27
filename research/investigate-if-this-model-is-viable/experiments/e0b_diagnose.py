"""E0b: diagnose why |det| lost to cosine in E0.

Suspects:
  (a) E0 never orthonormalised the two columns, so |det| scaled with norm
      products. The paper normalises the Plucker vector, which for
      non-orthonormal columns is equivalent to orthonormalising.
  (b) consecutive residual states are nearly collinear, so the 2-subspace is
      degenerate and its second direction is noise.
  (c) delta=1 is the worst lag; the paper pairs t with t+4..16.

Variants scored against the same labels:
  raw_det   = E0's |det| on unnormalised columns
  orth_det  = |det| on orthonormalised columns (the paper's geometry)
  diff_cos  = cos(z_t - z_{t-1}, z_i - z_{i-1})   (transition content, no geometry)
  state_cos = cos(z_t, z_i)                        (E0 winner)
  lag_det   = orth_det with pairing (z_t, z_{t-delta})
"""
import sys

import numpy as np

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import (CORPUS, MIN_GAP, N_BYTES, R, hidden_states,
                             load_model, reduce_pca)
import torch  # noqa: E402


def orth_basis(a, b):
    """Orthonormal basis (r x 2) of span(a, b); returns basis and sin(theta)."""
    a = a / (np.linalg.norm(a) + 1e-12)
    proj = b @ a
    perp = b - proj * a
    n = np.linalg.norm(perp)
    return a, perp / (n + 1e-12), float(n / (np.linalg.norm(b) + 1e-12))


def scores(pair_u, pair_v_list):
    """|det| on orthonormalised pairs. pair_u: (2, r). pair_v: (n, 2, r)."""
    ua, ub, _ = orth_basis(pair_u[0], pair_u[1])
    U = np.stack([ua, ub], 1)                      # r x 2
    A = pair_v_list[:, 0]
    B = pair_v_list[:, 1]
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    proj = (B * an).sum(1, keepdims=True) * an
    bn = B - proj
    nb = np.linalg.norm(bn, axis=1, keepdims=True)
    bn = bn / (nb + 1e-12)
    V = np.stack([an, bn], -1)                     # n x r x 2
    g = np.einsum("ri,nrj->nij", U, V)
    return np.abs(np.linalg.det(g)), float((nb < 1e-3).mean())


def raw_det(pair_u, pair_v):
    g = np.einsum("ri,nrj->nij", pair_u.T, pair_v.transpose(0, 2, 1))
    return np.abs(np.linalg.det(g))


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


def keys(arr, k):
    n = len(arr) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for j in range(k):
        key = (key << 8) | arr[j:j + n].astype(np.int64)
    return key


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:N_BYTES]
    arr = np.frombuffer(data, dtype=np.uint8)
    model = load_model().to(device)
    tokens = torch.tensor(list(data), dtype=torch.long)
    z = hidden_states(model, tokens, device, layers=(5,))[5]
    zr = reduce_pca(z, R)

    # ---- degeneracy check on consecutive pairs
    unit = zr / np.linalg.norm(zr, axis=1, keepdims=True)
    consec = (unit[1:] * unit[:-1]).sum(1)
    sin_theta = np.sqrt(np.clip(1 - consec ** 2, 0, None))
    print(f"consecutive-state cosine: mean={consec.mean():.4f} p05={np.quantile(consec,0.05):.4f} "
          f"min={consec.min():.4f}")
    print(f"sin(theta) between consecutive states: mean={sin_theta.mean():.4f} "
          f"p05={np.quantile(sin_theta,0.05):.4f} p95={np.quantile(sin_theta,0.95):.4f}")

    rng = np.random.default_rng(0)
    res = {}
    lags = (1, 2, 4, 8, 16)
    for label_k in (1, 4):
        out = {k: [] for k in ("raw_det", "orth_det", "diff_cos", "state_cos")}
        lag_out = {d: [] for d in lags}
        degen = []
        for _ in range(300):
            t = int(rng.integers(MIN_GAP + 1, len(data) - 32))
            slots = np.arange(0, t - MIN_GAP)
            if len(slots) < 100:
                continue
            if len(slots) > 4096:
                slots = np.sort(rng.choice(slots, 4096, replace=False))
            kk = keys(arr, label_k)
            match = kk[slots] == kk[t]
            if match.sum() == 0:
                continue
            pair_u = np.stack([zr[t - 1], zr[t]])
            pair_v = np.stack([zr[slots - 1], zr[slots]], axis=1)
            s_orth, dg = scores(pair_u, pair_v)
            degen.append(dg)
            out["raw_det"].append(auc(raw_det(pair_u, pair_v), match))
            out["orth_det"].append(auc(s_orth, match))
            out["diff_cos"].append(auc(cos_rows(zr[t] - zr[t - 1], zr[slots] - zr[slots - 1]), match))
            out["state_cos"].append(auc(cos_rows(zr[t], zr[slots]), match))
            for d in lags:
                if t - d < 0:
                    lag_out[d].append(float("nan"))
                    continue
                pu = np.stack([zr[t - 1], zr[t]]) if d == 1 else np.stack([zr[t - d], zr[t]])
                s_lag, _ = scores(pu, pair_v)
                lag_out[d].append(auc(s_lag, match))
        res[label_k] = (out, lag_out, float(np.mean(degen)))

    print("\nAUC by scorer (label = next-k bytes)")
    print("label  raw_det  orth_det  diff_cos  state_cos  degenerate_pairs")
    for label_k, (out, _, dg) in res.items():
        print(f"  next{label_k}  " + "  ".join(f"{np.nanmean(out[k]):.3f}" for k in
              ("raw_det", "orth_det", "diff_cos", "state_cos")) + f"     {dg:.3f}")

    print("\nAUC of orth_det by lag (label = next-4 bytes)")
    out, lag_out, _ = res[4]
    for d in lags:
        print(f"  delta={d:2d}: {np.nanmean(lag_out[d]):.3f}")


if __name__ == "__main__":
    main()
