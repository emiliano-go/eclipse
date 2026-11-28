"""Capacity suite — review 2 C3/C5, review 3 priority 1.

The five measurements, taken together, on the memory organ itself:
  1. Frobenius norm per level        — state growth
  2. spectral norm per level         — dominant amplification direction
  3. read saturation fraction        — loss of output dynamic range
  4. retrieval accuracy              — THE metric: memories RETRIEVABLE,
                                       not memories written
  5. interference vs writes          — degradation under load

Key plots (review 3): retrieval accuracy vs stored associations, and vs
subsequent updates. Variants: scalar gates (v2 default), GDN-2 channel gates
(v2 gdn2), and the bounded coupling (slow2). Keys drawn from rank-r subspaces
for the similarity sweep; competitors share one key with different values.

The update rules replicate v2/slow2 exactly; gates are driven by random
bounded z (worst case: no learned adaptation). Runs on CPU in seconds.
"""
import json

import torch

torch.manual_seed(0)
D = 128
LEVELS, BRANCH = 4, 4


def kh(k):
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


def update(mems, k, v, lvl, variant, z):
    k = kh(k)
    M = mems[lvl]
    mk = M @ k
    upd = torch.outer(v - mk, k)
    if variant == "scalar":
        mems[lvl] = M + upd
    elif variant == "gdn2":
        b = torch.sigmoid(torch.randn(D) * 0.3)
        w = torch.sigmoid(torch.randn(D) * 0.3)
        mems[lvl] = b[:, None] * M + w[:, None] * upd
    elif variant == "bounded":
        b = 0.5 + 0.5 * torch.sigmoid(torch.randn(D) * 0.3)
        w = (1.0 - b) * torch.sigmoid(torch.randn(D) * 0.3)
        mems[lvl] = b[:, None] * M + w[:, None] * upd
    return mems


def level_for(i, branch=BRANCH):
    for lvl in range(LEVELS - 1, 0, -1):
        if (i + 1) % (branch ** lvl) == 0:
            return lvl
    return 0


def make_keys(n, rank):
    g = torch.Generator().manual_seed(1)
    base = torch.randn(rank, D, generator=g)
    coef = torch.randn(n, rank, generator=g)
    keys = coef @ base
    return keys / keys.norm(dim=-1, keepdim=True)


def run(n=256, rank=D, distractors=0, competitors=1, variant="scalar",
        flat=False, probe_every=False):
    g = torch.Generator().manual_seed(2)
    mems = [torch.zeros(D, D) for _ in range(LEVELS)]
    if flat:
        lvl_of = lambda i: 0
    else:
        lvl_of = level_for
    keys = make_keys(n, rank)
    vals = torch.tanh(torch.randn(n, D, generator=g) * 1.5)
    where = []
    for i in range(n):
        for c in range(competitors):
            v = vals[i] if c == 0 else torch.tanh(torch.randn(D, generator=g))
            z = torch.tanh(torch.randn(D, generator=g))
            mems = update(mems, keys[i], v, lvl_of(i), variant, z)
            if c == 0:
                where.append(lvl_of(i))
    if distractors:
        dk = make_keys(distractors, rank)
        for j in range(distractors):
            z = torch.tanh(torch.randn(D, generator=g))
            mems = update(mems, dk[j], torch.tanh(torch.randn(D, generator=g)),
                          lvl_of(n + j), variant, z)
    # probe: retrieval error on the level the pair was written to
    errs, sats = [], 0
    for i in range(n):
        l = where[i] if not flat else 0
        r = mems[l] @ kh(keys[i])
        errs.append(float((r - vals[i]).norm() / vals[i].norm()))
        sats += float((r.abs() > 0.95 * 3.0).float().mean())
    acc = sum(1 for e in errs if e < 0.5) / n
    fro = [float(m.norm()) for m in mems]
    spec = [float(torch.linalg.matrix_norm(m, ord=2)) for m in mems]
    return {"n": n, "rank": rank, "distract": distractors, "comp": competitors,
            "variant": variant, "flat": flat,
            "retrieval_acc": round(acc, 4),
            "mean_rel_err": round(sum(errs) / len(errs), 4),
            "read_sat_frac": round(sats / n, 4),
            "fro": [round(f, 1) for f in fro],
            "spec": [round(s, 1) for s in spec]}


def main():
    rows = []
    # A: accuracy vs stored associations (the key plot)
    for n in [32, 64, 128, 256, 512, 1024, 2048]:
        rows.append({"sweep": "vs_stored", **run(n=n)})
    # B: accuracy vs subsequent updates (the second key plot)
    for m in [0, 256, 1024, 4096, 16384]:
        rows.append({"sweep": "vs_updates", **run(n=256, distractors=m)})
    # C: key similarity
    for r in [128, 32, 8]:
        rows.append({"sweep": "key_similarity", **run(n=256, rank=r)})
    # D: competing associations per key
    for c in [1, 2, 4, 8]:
        rows.append({"sweep": "competitors", **run(n=256, competitors=c)})
    # E: gate variants at fixed load
    for v in ["scalar", "gdn2", "bounded"]:
        rows.append({"sweep": "gates", **run(n=256, variant=v)})
        rows.append({"sweep": "gates_heavy", **run(n=1024, distractors=4096, variant=v)})
    # F: flat vs cadence hierarchy
    rows.append({"sweep": "flat_vs_levels", **run(n=256, flat=True)})
    rows.append({"sweep": "flat_vs_levels", **run(n=256, flat=False)})
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
