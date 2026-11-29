"""Is the index store still one summary per reference tile?

The fast path widens the query block, and the old store broadcast the block
summary over every key in it. At a 64-byte block that is exactly right, because
the block is the tile. At 512 it is not: one vector would stand for eight
passages, so the index would answer with an average of a page.

Three things are checked.

1. At tile 64 nothing moved: logits and every index tensor match the previous
   implementation bit for bit, which is what lets the earlier measurements stand.
2. At tile 512 the summaries are per reference tile: eight distinct vectors per
   512-byte block, each held by exactly its own 64 bytes, against one vector for
   all 505 stored keys before.
3. The arithmetic at one sub-tile reduces to the old broadcast, so the two paths
   cannot drift apart at the width where they must agree.

Assertions are made on the store call itself, not on the table afterwards. A
slot read cannot attribute a vector to a position: repeated 8-grams inside one
block are deliberately collapsed to the last writer (audit F1), so this 512-byte
window writes 505 keys into 422 slots and the losers are unreadable on purpose.
"""
import importlib.util
import subprocess
import sys

import torch

LOOM = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom"
REPO = "/home/eclipse/Documents/GitHub/eclipse"
CKPT = "/data/ornith-byte/loom8_v7.pt"
SUBPATH = "research/investigate-if-this-model-is-viable/loom/v6.py"

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, LOOM)

from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402
import v6  # noqa: E402


def old_forward():
    """The committed Loom6.forward, imported beside the live one."""
    src = subprocess.run(["git", "-C", REPO, "show", f"HEAD:{SUBPATH}"],
                         capture_output=True, text=True, check=True).stdout
    path = "/tmp/v6_old.py"
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("v6_old", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v6_old"] = mod
    spec.loader.exec_module(mod)
    return mod.Loom6.forward


def document(n):
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    cur = []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        if any(int(b) == 257 for b in row[1:]):
            cur.extend(int(b) for b in row)
            break
        cur.extend(int(b) for b in row)
    return cur[:n]


def new_index(model, bits=18):
    return v6.PersistentIndex(table_bits=bits, d=model.d, device="cuda")


def capture(model, ids, tile, fwd):
    """Run one forward and return (logits, [(keys, summaries)])."""
    idx = new_index(model)
    calls = []
    real = idx.store
    idx.store = lambda k, z: (calls.append((k.detach().clone(), z.detach().clone())),
                              real(k, z))[1]
    model.tile = tile
    with torch.no_grad():
        logits, _ = fwd(model, ids, ids_cpu=ids.cpu(), persistent_index=idx)
    idx.store = real
    return logits, calls, idx


def main():
    doc = document(2048)
    model = load_model(CKPT)
    old = old_forward()
    dev = next(model.parameters()).device
    ok = True
    report = {}

    # 1. tile 64: identical to the implementation it replaces
    ids = torch.tensor([doc], dtype=torch.long, device=dev)
    la, _, ia = capture(model, ids, 64, old)
    lb, cb, ib = capture(model, ids, 64, v6.Loom6.forward)
    report["tile64"] = {
        "max_abs_logit_diff": float((la - lb).abs().max()),
        "table_equal": bool(torch.equal(ia.table, ib.table)),
        "fp_equal": bool(torch.equal(ia.fp, ib.fp)),
        "seen_equal": bool(torch.equal(ia.seen, ib.seen)),
        "store_calls": len(cb),
        "slots_written": int((ib.seen > 0).sum()),
    }
    ok &= (report["tile64"]["max_abs_logit_diff"] == 0.0
           and report["tile64"]["table_equal"]
           and report["tile64"]["fp_equal"]
           and report["tile64"]["seen_equal"])
    print(report["tile64"], flush=True)

    # 2. tile 512: per reference tile, against one vector per block before
    n = 512
    ids5 = torch.tensor([doc[:n]], dtype=torch.long, device=dev)
    _, cnew, _ = capture(model, ids5, n, v6.Loom6.forward)
    _, cold, _ = capture(model, ids5, n, old)
    _, c64, _ = capture(model, ids5, 64, v6.Loom6.forward)
    k_new, z_new = cnew[0]
    k_old, z_old = cold[0]
    k_64 = torch.cat([k for k, _ in c64])
    # one block starting at 0, so the admitted positions follow the tile rule
    loc = torch.arange(n, device=dev)
    pos_new = loc[(loc % 64) >= 7]
    assert pos_new.numel() == k_new.numel(), "admission count disagrees"
    groups = {}
    for i in range(z_new.shape[0]):
        # position of the i-th stored key in the block, then its reference tile
        groups.setdefault(int(pos_new[i]) // 64, []).append(z_new[i])
    per_tile = {g: len(torch.unique(torch.stack(vs), dim=0))
                for g, vs in sorted(groups.items())}
    tile_vecs = torch.stack([vs[0] for _, vs in sorted(groups.items())])
    report["tile512"] = {
        "store_calls": len(cnew),
        "stored_keys": int(k_new.numel()),
        "reference_store_calls": len(c64),
        "distinct_summaries_new": len(torch.unique(z_new, dim=0)),
        "distinct_summaries_old": len(torch.unique(z_old, dim=0)),
        "distinct_per_reference_tile": per_tile,
        "one_per_tile": bool(all(v == 1 for v in per_tile.values())),
        "tiles_distinct_from_each_other": len(torch.unique(tile_vecs, dim=0)),
        "keys_match_64_run": bool(torch.equal(k_new, k_64)),
    }
    ok &= (report["tile512"]["distinct_summaries_new"] == 8
           and report["tile512"]["distinct_summaries_old"] == 1
           and report["tile512"]["one_per_tile"]
           and report["tile512"]["tiles_distinct_from_each_other"] == 8
           and report["tile512"]["keys_match_64_run"])
    print(report["tile512"], flush=True)

    # 3. one sub-tile reduces to the broadcast
    d, tile = model.d, 64
    hh = torch.randn(1, tile, d, device=dev)
    zs_sub = torch.tanh(hh.view(1, 1, tile, d).mean(dim=2))[
        :, torch.arange(7, tile, device=dev) // tile]
    zs_old = torch.tanh(hh.mean(dim=1)).unsqueeze(1).expand(1, tile - 7, d)
    report["nsub1"] = {"equal": bool(torch.equal(zs_sub, zs_old))}
    ok &= report["nsub1"]["equal"]
    print(report["nsub1"], flush=True)

    print("VERDICT", "pass" if ok else "fail", flush=True)


if __name__ == "__main__":
    main()
