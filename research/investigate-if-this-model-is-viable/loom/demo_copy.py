"""Copy-during-writing: does the gate write a far phrase back verbatim?

Stream = doc0[0:1024] (contains PHRASE at 400) + doc1[0:2048] of filler +
doc2[0:12] (the trigger = PHRASE[:12]). Distance ~3000 bytes, far outside
the 128-byte attention window, so only the ByteIndex+CopyGate can do it.

Generate 20 bytes greedily twice: gate ON vs gate OFF, and score exact
match against the true continuation PHRASE[12:32]. A copy-capable model
scores ~20/20 with the gate on and near 0 with it off.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from loomloop import LoomLoop  # noqa: E402
from writegood import render  # noqa: E402

dev = "cuda"


def build(va, plen=20, trigger=12):
    d0 = torch.as_tensor(va[0][0])[:1024].tolist()
    d1 = torch.as_tensor(va[2][0])[:2048].tolist()
    d2 = torch.as_tensor(va[3][0])[:2500].tolist()
    phrase = d0[400:400 + plen]
    stream = d0 + d1 + d2 + phrase[:trigger]
    truth = phrase[trigger:]
    return stream, truth, phrase


def run(model, stream, n, copy_on):
    loop = LoomLoop(model)
    for b in stream:
        loop.step(b, copy_on=copy_on)
    out = []
    lp = loop.step(stream[-1], copy_on=copy_on)
    for _ in range(n):
        nb = int(lp.argmax())
        out.append(nb)
        lp = loop.step(nb, copy_on=copy_on)
    return out


def match(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev,
                    weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    stream, truth, phrase = build(va)
    print(json.dumps({"stage": "setup", "stream_len": len(stream),
                      "distance": len(stream) - 412,
                      "phrase": render(phrase),
                      "truth": render(truth)}), flush=True)
    for label, on in (("gate_on", True), ("gate_off", False)):
        out = run(model, stream, len(truth), on)
        print(json.dumps({"stage": label,
                          "prefix_match": match(out, truth),
                          "of": len(truth),
                          "text": render(out)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

