"""E0d: does the pair key only become informative when one member is the future?

E0c showed cos(current)=0.982, cos(previous)=0.875, and any product lands at
0.860-0.943. Prediction: a PAIR of FUTURE states would be far more informative,
because z_{t+1} encodes the token being predicted. That is exactly what the
Grassmann paper pairs (t, t+Delta), and it is unavailable causally.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import (CORPUS, MIN_GAP, N_BYTES, R, hidden_states,
                             load_model, reduce_pca)
from e0b_diagnose import keys  # noqa: E402
from e0c_dilution import auc, cos_rows  # noqa: E402


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:N_BYTES]
    arr = np.frombuffer(data, dtype=np.uint8)
    model = load_model().to(device)
    z = hidden_states(model, torch.tensor(list(data)), device, layers=(5,))[5]
    zr = reduce_pca(z, R)
    rng = np.random.default_rng(0)

    acc = {k: [] for k in ("cos_t", "cos_prev", "cos_next", "prod_past", "prod_future")}
    for _ in range(300):
        t = int(rng.integers(MIN_GAP + 2, len(data) - 40))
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
        c_n = cos_rows(zr[t + 1], zr[slots + 1])   # the leak
        acc["cos_t"].append(auc(c_t, match))
        acc["cos_prev"].append(auc(c_p, match))
        acc["cos_next"].append(auc(c_n, match))
        acc["prod_past"].append(auc(c_t * c_p, match))
        acc["prod_future"].append(auc(c_t * c_n, match))

    print("scorer        AUC")
    for k, v in acc.items():
        print(f"  {k:12s} {np.nanmean(v):.3f}")


if __name__ == "__main__":
    main()
