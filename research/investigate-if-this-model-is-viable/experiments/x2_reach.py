"""X2 -- does a byte-level bank reach beyond the model's 1024-byte window?"""
import sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import hidden_states, load_model  # noqa: E402

CORPUS = "/data/ornith-byte/corpus/val.txt"
N_BYTES = 16384
BANDS = [(64, 256), (256, 1024), (1024, 4096), (4096, 16384)]
LABEL, N_Q = 4, 200


def cos_np(z, t, s):
    return (z[s] @ z[t]) / (np.linalg.norm(z[s], axis=1) * np.linalg.norm(z[t]) + 1e-12)


def bkeys(arr, k):
    n = len(arr) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for j in range(k):
        key = (key << 8) | arr[j:j + n].astype(np.int64)
    return key


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:N_BYTES]
    arr = np.frombuffer(data, np.uint8)
    model = load_model().to(dev)
    Z = hidden_states(model, torch.tensor(list(data)), dev, layers=(5,))[5]
    z = Z - Z.mean(0, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    kk = bkeys(arr, LABEL)
    rng = np.random.default_rng(0)
    print("band            n   top1  base    lift")
    for lo, hi in BANDS:
        hits, bases, tried = [], [], 0
        for _ in range(N_Q * 5):
            if tried >= N_Q:
                break
            top = min(hi, len(data) - 16)
            if top <= lo + 32:
                continue
            t = int(rng.integers(top + 1, len(data) - 8))
            cand = np.arange(t - hi, t - lo)
            if len(cand) < 32:
                continue
            if len(cand) > 4096:
                cand = rng.choice(cand, 4096, replace=False)
            m = kk[cand] == kk[t]
            hits.append(bool(m[np.argmax(cos_np(z, t, cand))]))
            bases.append(float(m.mean()))
            tried += 1
        if tried:
            print(f"[{lo:5d},{hi:6d}) {tried:4d} {np.mean(hits):.3f}  {np.mean(bases):.4f}  "
                  f"{np.mean(hits)/max(np.mean(bases),1e-12):5.1f}x")


if __name__ == "__main__":
    main()
