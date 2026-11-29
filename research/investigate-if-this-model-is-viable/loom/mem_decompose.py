"""Who actually carries the memory signal: the bank, or the delta state?

consolidate2 trains only slow.*, and two steps of that moved held-out CE by
exactly 0.0 on every doc. That is only possible if the delta path contributes
nothing to the forward pass. This measures the four-way decomposition instead
of inferring it.
"""
import contextlib
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"


@contextlib.contextmanager
def bank_off(model):
    saved = {n: model.gates.value(n) for n in model.gates.names}
    for n in model.gates.names:
        if "bank" in n:
            model.gates.open_(n, value=0.0)
    try:
        yield
    finally:
        for n, v in saved.items():
            model.gates.open_(n, value=v)


@contextlib.contextmanager
def slow_off(model):
    orig = model.slow.step
    model.slow.step = lambda z, mems, ti: torch.zeros_like(orig(z, mems, ti))
    try:
        yield
    finally:
        model.slow.step = orig


@torch.no_grad()
def ce(model, ids):
    lg, _ = model(ids, ids_cpu=ids.cpu())
    return float(F.cross_entropy(lg[0, :-1].reshape(-1, 260).float(),
                                 ids[0, 1:].reshape(-1)))


def main():
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev,
                    weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0])[None].to(dev) for i in range(8)]
    modes = {
        "full": contextlib.nullcontext(),
        "bank_off": bank_off(model),
        "slow_off": slow_off(model),
    }
    acc = {}
    for name in modes:
        vals = []
        for ids in docs:
            ctx = (bank_off(model) if name == "bank_off" else
                   slow_off(model) if name == "slow_off" else
                   contextlib.nullcontext())
            with ctx:
                vals.append(ce(model, ids))
        acc[name] = vals
    both = []
    for ids in docs:
        with bank_off(model), slow_off(model):
            both.append(ce(model, ids))

    base = acc["full"]
    row = {k: round(sum(v) / len(v), 5) for k, v in acc.items()}
    row["both_off"] = round(sum(both) / len(both), 5)
    deltas = {k: round(row[k] - row["full"], 5) for k in row if k != "full"}
    print(json.dumps({"stage": "decompose", "ce": row, "cost_of_losing": deltas,
                      "gates": {n: round(float(model.gates.value(n)), 4)
                                for n in model.gates.names}}), flush=True)


if __name__ == "__main__":
    main()

