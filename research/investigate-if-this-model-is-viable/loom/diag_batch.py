"""Isolate the batching bug: identical rows must stay identical."""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop import LoomLoop  # noqa: E402
from loomloop_batch import BatchLoop  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    stream = torch.as_tensor(va[0][0])[:96].tolist()

    # 1. eight IDENTICAL streams must produce eight identical rows
    B = 8
    bl = BatchLoop(model, B, )
    lp = None
    for i in range(len(stream)):
        lp = bl.step([stream[i]] * B)
    spread = float((lp - lp[0:1]).abs().max())
    print(json.dumps({"stage": "identical_rows",
                      "max_row_spread": round(spread, 6),
                      "pass": bool(spread < 1e-5)}), flush=True)

    # 2. base path only: batch vs single stream
    b2 = BatchLoop(model, B)
    lp_b = None
    for i in range(len(stream)):
        lp_b = b2.step([stream[i]] * B, copy_on=False)
    loop = LoomLoop(model)
    lp_s = None
    for b in stream:
        lp_s = loop.step(b, copy_on=False)
    d = float((lp_b[0] - lp_s).abs().max())
    print(json.dumps({"stage": "base_vs_single", "max_diff": round(d, 6),
                      "pass": bool(d < 1e-4)}), flush=True)

    # 3. where does it diverge first?
    b3 = BatchLoop(model, B)
    loop3 = LoomLoop(model)
    first = None
    for i in range(len(stream)):
        a = b3.step([stream[i]] * B, copy_on=False)[0]
        c = loop3.step(stream[i], copy_on=False)
        dd = float((a - c).abs().max())
        if dd > 1e-4 and first is None:
            first = {"step": i, "diff": round(dd, 5),
                     "has_bank": b3.bank is not None,
                     "tile_n": b3.tile_n}
    print(json.dumps({"stage": "first_divergence", "at": first}), flush=True)


if __name__ == "__main__":
    main()
