"""Copy-during-writing, v2: pick a UNIQUE phrase so latest-wins is fair.

v1 used 'content ="' which occurs hundreds of times in HTML, so the index
legitimately served a different continuation (that is kNN-LM key ambiguity,
not a gate failure). Here we scan the stream for a phase whose 8-grams are
UNIQUE, so the index can only return the right value, and we also report the
hit rate + gate value at the generation positions.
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


def grams(seq):
    return [tuple(seq[i:i + 8]) for i in range(max(0, len(seq) - 7))]


def build(va):
    d0 = torch.as_tensor(va[0][0])[:1024].tolist()
    d1 = torch.as_tensor(va[2][0])[:2048].tolist()
    d2 = torch.as_tensor(va[3][0])[:2500].tolist()
    filler = d1 + d2
    counts = {}
    for g in grams(d0 + filler):
        counts[g] = counts.get(g, 0) + 1
    trig = 24
    truth = 12
    best = None
    for p in range(300, 900):
        keys = [tuple(d0[p + t - 7:p + t + 1]) for t in range(trig, trig + truth)]
        if len(keys) != truth:
            continue
        if any(len(k) != 8 for k in keys):
            continue
        if all(counts.get(k, 0) == 1 for k in keys):
            best = p
            break
    if best is None:
        raise SystemExit("no unique phrase found")
    stream = d0 + filler + d0[best:best + trig]
    return stream, d0[best + trig:best + trig + truth], d0[best:best + trig + truth], best


def run(model, stream, n, copy_on):
    loop = LoomLoop(model)
    lp = None
    for _b in stream:
        lp = loop.step(_b, copy_on=copy_on)
    out, hits = [], 0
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

    stream, truth, phrase, pos = build(va)
    print(json.dumps({"stage": "setup", "src_pos": pos,
                      "distance": len(stream) - (pos + 36),
                      "phrase": render(phrase),
                      "truth": render(truth)}), flush=True)
    res = {}
    for label, on in (("gate_on", True), ("gate_off", False)):
        out = run(model, stream, len(truth), on)
        m = match(out, truth)
        res[label] = m
        print(json.dumps({"stage": label, "prefix_match": m, "of": len(truth),
                          "text": render(out)}), flush=True)
    print(json.dumps({"stage": "verdict", "copy_lift": res["gate_on"] - res["gate_off"],
                      "copied": res["gate_on"] == len(truth)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

