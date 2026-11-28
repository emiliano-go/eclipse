"""The 20-minute diagnostic: is the far-retrieval failure the GATE or the READ?

Freeze the index gate at its 1K-learned behavior (a constant scalar — the mean
gate value at training distances) and re-measure at 4K. If CE drops to <= 15.33
(the no-index baseline), the distance conditioning is noise and the gate is
the whole problem. If it stays at 15.53, the read content is OOD.
"""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v5 import Loom5  # noqa: E402
from runv4 import make_variant  # noqa: E402

dev = "cuda"


def span_ce(model, ids, lo=4096, hi=4160):
    with torch.no_grad():
        lg = model(ids, ids_cpu=ids.cpu())
        preds = lg[:, lo - 1:hi - 1].reshape(-1, 260).float()
        targets = ids[:, lo:hi].reshape(-1)
        return float(F.cross_entropy(preds, targets))


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom7_retrieval.pt", map_location=dev, weights_only=False)
    model = Loom5(d=128, layers=8, **ck.get("arm_kw", dict(
        levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True))).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)

    results = {}

    # 1. The as-trained gate (the current behavior)
    for name, kwv in [("aligned", dict(put=True)), ("no_copy", dict(put=False))]:
        s = make_variant(va, phrase, **kwv)
        results[f"trained_gate_{name}"] = round(span_ce(model, s), 4)
        print(json.dumps({"gate": "trained", "variant": name,
                          "ce_span": results[f"trained_gate_{name}"]}), flush=True)

    # 2. Freeze the gate to a CONSTANT (the distance-blind version):
    #    replace the learned idx_gate Linear(d,1) with its mean output
    #    over the 1K training range — a scalar lambda.
    with torch.no_grad():
        # Compute the mean gate value on a 1K stream (the training distance regime)
        ids_1k = torch.as_tensor(va[0][0])[None].to(dev)
        lg = model(ids_1k, ids_cpu=ids_1k.cpu())
        # The gate output is sigmoid(idx_gate(snapshot)); estimate its mean
        # by running a probe through the gate weight
        gate_w = model.idx_gate.weight  # (1, d)
        # sample a typical hidden state
        h = torch.randn(1000, model.d, device=dev)
        gate_vals = torch.sigmoid(h @ gate_w.T).mean().item()
    results["mean_gate_value"] = round(gate_vals, 4)
    print(json.dumps({"gate": "mean_1k_value", "value": results["mean_gate_value"]}), flush=True)

    # 3. Replace the gate with a fixed scalar: always use the index at the
    #    same strength regardless of distance (the kNN-LM lambda approach)
    original_forward = model.idx_gate.forward
    def fixed_gate(x):
        return torch.full_like(x, gate_vals)
    model.idx_gate.forward = fixed_gate
    for name, kwv in [("aligned", dict(put=True)), ("no_copy", dict(put=False))]:
        s = make_variant(va, phrase, **kwv)
        results[f"frozen_gate_{name}"] = round(span_ce(model, s), 4)
        print(json.dumps({"gate": "frozen_constant", "variant": name,
                          "ce_span": results[f"frozen_gate_{name}"]}), flush=True)
    model.idx_gate.forward = original_forward

    # 4. Also try: gate fully open (1.0 — maximum trust in the index)
    def open_gate(x):
        return torch.ones_like(x)
    model.idx_gate.forward = open_gate
    for name, kwv in [("aligned", dict(put=True)), ("no_copy", dict(put=False))]:
        s = make_variant(va, phrase, **kwv)
        results[f"open_gate_{name}"] = round(span_ce(model, s), 4)
        print(json.dumps({"gate": "fully_open_1.0", "variant": name,
                          "ce_span": results[f"open_gate_{name}"]}), flush=True)
    model.idx_gate.forward = original_forward

    # 5. And: gate fully closed (0.0 — no index at all)
    def closed_gate(x):
        return torch.zeros_like(x)
    model.idx_gate.forward = closed_gate
    for name, kwv in [("aligned", dict(put=True))]:
        s = make_variant(va, phrase, **kwv)
        results[f"closed_gate_{name}"] = round(span_ce(model, s), 4)
        print(json.dumps({"gate": "fully_closed_0.0", "variant": name,
                          "ce_span": results[f"closed_gate_{name}"]}), flush=True)
    model.idx_gate.forward = original_forward

    # The verdict
    trained = results["trained_gate_aligned"]
    frozen = results["frozen_gate_aligned"]
    closed = results["closed_gate_aligned"]
    open_ = results["open_gate_aligned"]
    print(json.dumps({
        "verdict": {
            "trained_gate_ce": trained,
            "frozen_gate_ce": frozen,
            "closed_gate_ce": closed,
            "open_gate_ce": open_,
            "interpretation": (
                "GATE IS THE PROBLEM: freezing helps" if frozen < trained - 0.05
                else "READ CONTENT IS OOD: freezing does not help" if abs(frozen - trained) <= 0.05
                else "MIXED: see individual numbers"
            )
        }
    }), flush=True)


if __name__ == "__main__":
    main()
