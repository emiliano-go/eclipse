"""X4 -- planted-needle distant copy: can the bank reach past 4k?

The natural corpus has almost no exact 4-byte repeats beyond 4k, so X2 could
not answer this. Here a unique 8-byte needle is planted twice, `d` bytes apart,
and retrieval is only allowed to look at positions the model itself cannot see
(older than its 1024-byte window).

For each distance d:
  - source occurrence at s, second occurrence at t = s + d
  - query state = position t + k (k = 2 needle bytes already seen)
  - correct slot   = s + k
  - candidates     = positions < t - 1024  (beyond the model's window)
  - metric         = top-1 hit (within +-1) and rank of the correct slot

A random-position control measures how often top-1 "hits" with no needle.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import hidden_states, load_model  # noqa: E402

CORPUS = "/data/ornith-byte/corpus/val.txt"
N_BYTES = 98304
DISTANCES = (2048, 8192, 16384, 32768)
SEEDS_PER_D = 16
NEEDLE, SEEN = 8, 2


def make_data(rng):
    return bytearray(open(CORPUS, "rb").read()[:N_BYTES])


def planted(rng, data, d, n=SEEDS_PER_D):
    out = []
    for _ in range(n):
        t = int(rng.integers(d + 32, len(data) - NEEDLE - 8))
        s = t - d
        nd = bytes(rng.integers(0, 256, NEEDLE, dtype=np.uint8))
        if bytes(nd) in bytes(data):
            continue
        data[s:s + NEEDLE] = nd
        data[t:t + NEEDLE] = nd
        out.append((s, t))
    return out


def cos_top(z, q, slots):
    sc = z[slots] @ z[q]
    return int(slots[int(np.argmax(sc))]), float(np.max(sc))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model().to(dev)
    rng = np.random.default_rng(0)
    results = {}
    for d in DISTANCES:
        data = make_data(rng)
        pairs = planted(rng, data, d)
        Z = hidden_states(model, torch.tensor(list(bytes(data))), dev, layers=(5,))[5]
        z = Z - Z.mean(0, keepdims=True)
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        hits, ranks, chances = [], [], []
        for s, t in pairs:
            q = t + SEEN
            target = s + SEEN
            slots = np.arange(16, t - 1024)
            if len(slots) == 0 or target >= len(z) or q >= len(z):
                continue
            top, _ = cos_top(z, q, slots)
            hits.append(abs(top - target) <= 1)
            ranks.append(int((z[slots] @ z[q] > z[target] @ z[q]).sum()) + 1)
            chances.append(1 / len(slots))
        # control: random queries with no planted needle nearby
        ctrl = []
        for _ in range(SEEDS_PER_D):
            q = int(rng.integers(d + 32, len(z) - 8))
            slots = np.arange(16, q - 1024)
            if len(slots) == 0:
                continue
            top, _ = cos_top(z, q, slots)
            ctrl.append(min(abs(top - (p[0] + SEEN)) for p in pairs) <= 1)
        results[d] = dict(n=len(hits), top1=float(np.mean(hits)) if hits else float("nan"),
                          rank_med=float(np.median(ranks)) if ranks else float("nan"),
                          chance=float(np.mean(chances)) if chances else float("nan"),
                          ctrl=float(np.mean(ctrl)) if ctrl else float("nan"))
        r = results[d]
        print(f"d={d:6d}  n={r['n']:2d}  top1={r['top1']:.3f}  "
              f"median_rank={r['rank_med']:7.1f}  chance={r['chance']:.5f}  "
              f"lift={r['top1']/max(r['chance'],1e-12):7.1f}x  control_hit={r['ctrl']:.3f}")


if __name__ == "__main__":
    main()
