"""Decoder sweep: find the setting whose output looks like real text.

self_nats = the model's own CE on its generated continuation (lower = more
"typical"/self-consistent; real held-out text scores 0.4996). distinct4 =
fraction of distinct 4-grams (higher = less repetitive). GOOD writing sits
NEAR the real-text value: below it means degenerate repetition, far above
means off-distribution word salad.
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from writegood import generate, self_nats, stats, render  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--prompt_doc", type=int, default=1)
    ap.add_argument("--prompt_len", type=int, default=256)
    ap.add_argument("--gen_len", type=int, default=128)
    ap.add_argument("--samples", type=int, default=3)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    prompt = torch.as_tensor(va[a.prompt_doc][0])[:a.prompt_len].tolist()
    rows = []
    grid = [(8, 0.8), (16, 0.9), (16, 1.0), (32, 1.0), (64, 1.05), (64, 1.15)]
    for k, temp in grid:
        sn, d4, mr = [], [], []
        keep = None
        for _ in range(a.samples):
            g, _dt = generate(model, prompt, a.gen_len,
                              mode="topk", k=k, temp=temp)
            sn.append(self_nats(model, prompt, g))
            dd, rr = stats(g)
            d4.append(dd)
            mr.append(rr)
            keep = g
        rows.append({"k": k, "temp": temp,
                     "self_nats": round(sum(sn) / len(sn), 4),
                     "distinct4": round(sum(d4) / len(d4), 3),
                     "max_run": max(mr),
                     "text": render(keep)})
        print(json.dumps({kk: vv for kk, vv in rows[-1].items() if kk != "text"}),
              flush=True)
    best = min(rows, key=lambda r: abs(r["self_nats"] - 0.4996))
    print(json.dumps({"stage": "sweep_done", "real_text_self_nats": 0.4996,
                      "closest_to_real": {kk: best[kk] for kk in
                                          ("k", "temp", "self_nats", "distinct4")},
                      "best_text": best["text"], "rows": rows}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

