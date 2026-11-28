"""The held-out BPB verifier — the single number that Guards A/B/C depend on.

This is the objective external signal for the self-improvement loop:
it computes bits-per-byte (BPB) over the 8 fixed val docs, prints one
number, and exits. Guards A, B, and C all compare against this number.

Run: python loom/bpb.py [--ckpt PATH] [--verbose]
Prints: {"stage": "bpb", "bpb": X.XXXX, "ce": X.XXXX, "docs": 8, "bytes": N}
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402

dev = "cuda"


def compute_bpb(model, va, n_docs=8, tail=1024, persistent_index=None):
    """Bits per byte over the first n_docs val documents."""
    total_bits, total_bytes = 0.0, 0
    per_doc = []
    with torch.no_grad():
        for i in range(n_docs):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            out = model(ids, ids_cpu=ids.cpu(), persistent_index=persistent_index)
            lg = out[0] if isinstance(out, tuple) else out
            # CE on the last `tail` positions
            T = ids.shape[1]
            lo = max(T - tail, 1)
            preds = lg[:, lo - 1:T - 1].reshape(-1, 260).float()
            targets = ids[:, lo:T].reshape(-1)
            ce = float(F.cross_entropy(preds, targets))
            n_bytes = T - lo
            # CE is in nats/byte; BPB = CE / ln(2)
            bpb = ce / 0.6931471805599453
            total_bits += bpb * n_bytes
            total_bytes += n_bytes
            per_doc.append({"doc": i, "ce": round(ce, 4),
                            "bpb": round(bpb, 4), "bytes": n_bytes})
    overall_bpb = total_bits / max(1, total_bytes)
    overall_ce = overall_bpb * 0.6931471805599453
    return overall_bpb, overall_ce, per_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v6.pt")
    ap.add_argument("--model_type", default="v6", choices=["v6", "v5", "v4"])
    ap.add_argument("--n_docs", type=int, default=8)
    ap.add_argument("--tail", type=int, default=1024)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    # Load the model
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    if a.model_type == "v6":
        from v6 import Loom6
        model = Loom6(d=128, layers=8, **ck.get("arm_kw", dict(
            levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True))).to(dev)
    elif a.model_type == "v5":
        from v5 import Loom5
        model = Loom5(d=128, layers=8, **ck.get("arm_kw", dict(
            levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True))).to(dev)
    else:
        from v4 import Loom4
        model = Loom4(d=128, layers=8, **ck.get("kw", dict(
            levels=0, gdn2=False, use_index=False, exact_every=0, moe=False, zp=False))).to(dev)

    sd = ck["model"] if "model" in ck else ck
    model_keys = set(model.state_dict().keys())
    loadable = {k: v for k, v in sd.items() if k in model_keys}
    model.load_state_dict(loadable, strict=False)
    model.eval()

    # Open gates if present
    if hasattr(model, "gates") and "gates" in ck:
        for name, val in ck["gates"].items():
            if name in model.gates.names:
                model.gates.open_(name, value=val)

    # Reconstruct the serving configuration: v6's index is an external
    # object, so a v6 evaluation without it does NOT measure the full
    # system (the checkpoint stores the index state alongside the weights).
    pidx = None
    if a.model_type == "v6" and "index" in ck:
        from v6 import PersistentIndex
        pidx = PersistentIndex(table_bits=18, d=128, device=dev)
        ix = ck["index"]
        pidx.table = ix["table"].to(dev)
        pidx.seen = ix["seen"].to(dev)
        pidx.fp = ix["fp"].to(dev)
        pidx.age = ix["age"].to(dev)
        pidx.tick = int(ix.get("tick", 0))

    # dual-report: with the train-filled index (serving memory) AND with an
    # empty index (weights only). The gap between the two numbers is the
    # train-memory contribution (audit F3).
    bpb, ce, per_doc = compute_bpb(model, va, a.n_docs, a.tail,
                                   persistent_index=pidx.clone() if pidx else None)
    result = {"stage": "bpb", "bpb": round(bpb, 4), "ce": round(ce, 4),
              "docs": a.n_docs, "total_bytes": a.n_docs * a.tail}
    print(json.dumps(result))
    if pidx is not None:
        from v6 import PersistentIndex as _PI
        bpb_e, ce_e, _ = compute_bpb(model, va, a.n_docs, a.tail,
                                    persistent_index=_PI(table_bits=18, d=128,
                                                         device=dev))
        print(json.dumps({"stage": "bpb_empty_index", "bpb": round(bpb_e, 4),
                          "ce": round(ce_e, 4), "train_memory_gap":
                          round(bpb - bpb_e, 4)}))
    if a.verbose:
        for d in per_doc:
            print(json.dumps(d))


if __name__ == "__main__":
    main()
