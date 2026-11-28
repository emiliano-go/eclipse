"""Causality gold test for Loom6 (v6.forward + PersistentIndex), CPU-only.

Two streams identical on [0, p], divergent after. logits[:, 0..p] must be
bit-identical. Configs: no index / index pre-populated / slow path on /
index pre-populated with entries whose keys match the shared prefix.
"""
import copy
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402

DEV = "cpu"
T, P = 256, 200
torch.manual_seed(0)


def make_streams():
    a = torch.randint(0, 256, (1, T))
    b = a.clone()
    b[0, P + 1:] = torch.randint(0, 256, (T - P - 1,))
    return a, b


def fresh_index(model, pre_populate=False, seed_stream=None):
    idx = PersistentIndex(table_bits=10, d=model.d, device=DEV)
    if pre_populate:
        s = seed_stream
        keys = model.pack_keys(s)
        snaps = torch.randn(1, s.shape[1], model.d)
        idx.store(keys.reshape(-1), snaps.reshape(-1, model.d))
    return idx


def run(model, ids, idx):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=idx)
    return out[0] if isinstance(out, tuple) else out


def compare(tag, la, lb):
    a, b = la[0, :P + 1], lb[0, :P + 1]
    same = torch.equal(a, b)
    md = (a - b).abs().max().item()
    print(f"  {tag:34s} prefix bit-identical: {same}  max|diff|={md:.3e}")
    return same


def main():
    a, b = make_streams()
    seed_stream = torch.randint(0, 256, (1, 64))
    ok = True

    # 1. defaults: slow path ON (levels=4 gdn2=True), NO index
    m = Loom6(d=128, layers=8, levels=4, gdn2=True, use_index=False,
              exact_every=4, moe=True, zp=True).to(DEV)
    ok &= compare("slow on, no index", run(m, a, None), run(m, b, None))

    # 2. + persistent index (fresh, empty), storing during the pass
    m2 = Loom6(d=128, layers=8, levels=4, gdn2=True, use_index=True,
               exact_every=4, moe=True, zp=True).to(DEV)
    ok &= compare("index on, empty, per-stream copy",
                  run(m2, a, fresh_index(m2)), run(m2, b, fresh_index(m2)))

    # 3. index PRE-POPULATED (identical state for both streams)
    ia = fresh_index(m2, pre_populate=True, seed_stream=seed_stream)
    ib = copy.deepcopy(ia)
    ok &= compare("index pre-populated", run(m2, a, ia), run(m2, b, ib))

    # 4. same 3 but slow path OFF (levels=0) — index is the only organ
    m3 = Loom6(d=128, layers=8, levels=0, gdn2=False, use_index=True,
               exact_every=4, moe=False, zp=False).to(DEV)
    ia3 = fresh_index(m3, pre_populate=True, seed_stream=seed_stream)
    ok &= compare("index pre-pop, slow off", run(m3, a, ia3),
                  run(m3, b, copy.deepcopy(ia3)))

    # 5. adversarial: pre-populate with entries keyed by the SHARED PREFIX's
    # own 8-grams (positions <= P) — divergence must still not matter
    keys = m2.pack_keys(a[:, :P + 1])
    snaps = torch.randn(keys.numel(), m2.d)
    ia5 = PersistentIndex(table_bits=10, d=m2.d, device=DEV)
    ia5.store(keys.reshape(-1), snaps)
    ok &= compare("prefix-keyed pre-population", run(m2, a, ia5),
                  run(m2, b, copy.deepcopy(ia5)))

    # 6. same SHARED index object across both passes (cross-stream by
    # design) — reported but not required to pass
    shared = fresh_index(m2, pre_populate=True, seed_stream=seed_stream)
    la = run(m2, a, shared)
    lb = run(m2, b, shared)
    print(f"  {'shared index (expected cross-stream diff)':34s} "
          f"prefix bit-identical: {torch.equal(la[0,:P+1], lb[0,:P+1])}")

    print("CAUSAL AUDIT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
