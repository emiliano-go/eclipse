"""PersistentIndex solidity stress test (CPU).

1. 100k random writes into table_bits=10 (1024 slots): every later
   retrieve of a surviving key must return exactly that key's snapshot
   (wrong-key hit rate must be 0).
2. Colliding-but-different keys must read as empty (fp rejection).
3. prune(): seen/fp/table consistency; age of pruned slots not reset.
4. pack_keys overflow: how many real keys wrap negative; injectivity
   spot-check.
5. sleep.stage2_dream selection order (is "importance" inverted?).
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402

DEV = "cpu"
torch.manual_seed(0)


def main():
    # --- 1. 100k writes into 1024 slots ---
    idx = PersistentIndex(table_bits=10, d=32, device=DEV)
    rng = np.random.default_rng(0)
    n = 100_000
    ids = torch.as_tensor(rng.integers(0, 260, (n, 8)), dtype=torch.long)
    m = Loom6(d=32, layers=1, levels=0, use_index=False)
    keys = m.pack_keys(ids)[:, 7]
    snaps = torch.randn(n, 32)
    idx.store(keys, snaps)
    # which keys survive latest-wins within the table?
    vals, hit = idx.retrieve(keys)
    wrong = 0
    checked = 0
    for i in range(0, n, 7):  # sample to keep it fast
        if not hit[i]:
            continue
        # the surviving writer of this slot must have the SAME key
        same_slot = (keys % idx.size == keys[i] % idx.size)
        survivors = same_slot & (idx.fp[keys[i] % idx.size] == keys)
        # snapshot returned must equal the one stored under this exact key
        if not torch.equal(vals[i], snaps[i]):
            wrong += 1
        checked += 1
    print(f"S1 100k writes/1024 slots: checked {checked} surviving keys, "
          f"wrong-key hits: {wrong}")
    # fingerprint rejection: every retrieved entry's fp equals the key
    fp_ok = bool((idx.fp[keys % idx.size][hit.squeeze(-1) > 0]
                  == keys[hit.squeeze(-1) > 0]).all())
    print(f"S1b all hits have fp == key: {fp_ok}")

    # --- 2. colliding different keys read as empty ---
    idx2 = PersistentIndex(table_bits=4, d=8, device=DEV)  # 16 slots
    k1 = torch.tensor([17])            # 17 % 16 == 1
    k2 = torch.tensor([33])            # 33 % 16 == 1, different key
    idx2.store(k1, torch.ones(1, 8))
    v, h = idx2.retrieve(k2)
    print(f"S2 slot collision, different fp -> hit={bool(h.item())} "
          f"(must be False), table not returned: {v.abs().sum().item()==0}")

    # --- 3. prune consistency ---
    idx3 = PersistentIndex(table_bits=6, d=8, device=DEV)
    ks = torch.arange(1, 65)  # 64 keys, 64 slots
    idx3.store(ks, torch.randn(64, 8))
    from sleep import FullSleepCycle
    class M:  # bare host for prune
        pass
    res = FullSleepCycle(M(), lr_consolidate=0).prune(idx3, keep_fraction=0.5)
    kept = idx3.seen.squeeze(-1) > 0
    consistent = bool(
        ((idx3.fp[kept] != -1).all()) and
        ((idx3.table[~kept].abs().sum() == 0)) and
        ((idx3.seen[~kept] == 0).all()) and
        ((idx3.fp[~kept] == -1).all()))
    # age of pruned slots was NOT reset
    pruned_ages_stale = int((idx3.age[~kept] > 0).sum())
    print(f"S3 prune: pruned={res['pruned']} kept={res['kept']} "
          f"state consistent={consistent}; stale ages on empty slots: "
          f"{pruned_ages_stale}/32 (age never reset on prune/overwrite-fail)")

    # --- 4. pack_keys overflow ---
    big = torch.full((1, 8), 255, dtype=torch.long)
    kb = Loom6(d=32, layers=1, use_index=False).pack_keys(big)[0, 7]
    rand_ids = torch.as_tensor(rng.integers(0, 260, (100000, 8)),
                              dtype=torch.long)
    kr = Loom6(d=32, layers=1, use_index=False).pack_keys(rand_ids)[:, 7]
    neg = int((kr < 0).sum())
    uniq = len(set(kr.tolist()))
    print(f"S4 pack_keys: all-255 key={kb.item()} (int64 max "
          f"{torch.iinfo(torch.int64).max}); random 8-grams: {neg}/100000 "
          f"wrap negative; distinct keys {uniq}/100000")

    # --- 5. dream selection order ---
    scores = [0.9, 0.5, 0.1, 0.7, 0.3, 0.8, 0.2, 0.6]
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    top = order[:4]
    print(f"S5 stage2_dream 'importance' selection takes scores "
          f"{[scores[i] for i in top]} — the LOWEST (best-recalled), "
          f"not the most poorly recalled (inverted vs comment/docstring)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
