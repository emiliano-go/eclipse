"""Direct-span far evaluation — measures CE ON the repeated phrase itself.

Discovery: runv4's far variants used tail=64, which measures the 64 bytes
AFTER the second phrase occurrence [4236:4300) — an indirect, diluted effect.
The direct retrieval test (x39's design: CE on the phrase span [4096:4160),
where the first bytes of the phrase are in the window but the copy is 4K back)
is what this script measures on saved checkpoints. Both numbers are reported:
the indirect tail effect (consistency with the grid) and the direct span.
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v4 import Loom4  # noqa: E402
from runv4 import ARMS, make_variant  # noqa: E402

dev = "cuda"


def span_ce(model, ids, lo, hi):
    """CE for predicting positions [lo, hi) given everything before them."""
    with torch.no_grad():
        lg = model(ids, ids_cpu=ids.cpu())
        preds = lg[:, lo - 1:hi - 1].reshape(-1, 260).float()
        targets = ids[:, lo:hi].reshape(-1)
        return float(torch.nn.functional.cross_entropy(preds, targets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS.keys(), required=True)
    a = ap.parse_args()
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(f"/data/ornith-byte/loom4_{a.arm}.pt", map_location=dev)
    model = Loom4(d=128, layers=8, **ck["kw"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)
    out = {"arm": a.arm}
    with torch.no_grad():
        for name, kwv in [("aligned", dict(put=True)),
                          ("shifted_1b", dict(put=True, shift=1)),
                          ("multi_3", dict(put=True, n_occ=3)),
                          ("no_copy", dict(put=False))]:
            s = make_variant(va, phrase, **kwv)
            # DIRECT: CE on the phrase span itself [4096, 4160)
            out[f"direct_{name}"] = round(span_ce(model, s, 4096, 4160), 4)
    out["direct_aligned_delta"] = round(out["direct_no_copy"] - out["direct_aligned"], 4)
    out["direct_shifted_delta"] = round(out["direct_no_copy"] - out["direct_shifted_1b"], 4)
    out["direct_multi_delta"] = round(out["direct_no_copy"] - out["direct_multi_3"], 4)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
