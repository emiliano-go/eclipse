"""X3 -- can ONE cosine index serve internal memory AND an external corpus?"""
import sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import hidden_states, load_model  # noqa: E402

TRAIN, VAL = "/data/ornith-byte/corpus/train.txt", "/data/ornith-byte/corpus/val.txt"
N_TR, N_VA, LABEL, N_Q, MAXS = 32768, 16384, 4, 200, 8192


def bkeys(arr, k):
    n = len(arr) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for j in range(k):
        key = (key << 8) | arr[j:j + n].astype(np.int64)
    return key


def norm(z):
    z = z - z.mean(0, keepdims=True)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def run(label, qz, qk, qidx, iz, ik, iidx, rng):
    hits, base = [], []
    for t in qidx:
        cand = iidx if len(iidx) <= MAXS else rng.choice(iidx, MAXS, replace=False)
        m = ik[cand] == qk[t]
        hits.append(bool(m[np.argmax(iz[cand] @ qz[t])]))
        base.append(float(m.mean()))
    print(f"{label:26s} top1={np.mean(hits):.3f}  base={np.mean(base):.4f}  "
          f"lift={np.mean(hits)/max(np.mean(base),1e-12):6.1f}x")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = open(TRAIN, "rb").read()[:N_TR]
    va = open(VAL, "rb").read()[:N_VA]
    model = load_model().to(dev)
    Ztr = hidden_states(model, torch.tensor(list(tr)), dev, layers=(5,))[5]
    Zva = hidden_states(model, torch.tensor(list(va)), dev, layers=(5,))[5]
    ta, vv = np.frombuffer(tr, np.uint8), np.frombuffer(va, np.uint8)
    ktr, kva = bkeys(ta, LABEL), bkeys(vv, LABEL)
    m1 = min(len(Ztr), len(ktr)); ztr, ktr = norm(Ztr[:m1]), ktr[:m1]
    m2 = min(len(Zva), len(kva)); zva, kva = norm(Zva[:m2]), kva[:m2]
    rng = np.random.default_rng(0)
    print(f"train index {m1} slots | val queries {N_Q}")
    run("val -> val (internal)", zva, kva, np.arange(m2 // 2, m2 // 2 + N_Q),
        zva, kva, np.arange(0, m2 // 2), rng)
    run("val -> train (external)", zva, kva, np.arange(m2 // 2, m2 // 2 + N_Q),
        ztr, ktr, np.arange(16, m1), rng)


if __name__ == "__main__":
    main()
