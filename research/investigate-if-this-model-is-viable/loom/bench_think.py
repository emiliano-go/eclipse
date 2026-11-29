"""Does thinking help? Extra serial compute per byte, same weights.

"Thinking" here is looped depth at inference: the same block stack is applied
k times to the same hidden state before predicting, so a byte costs k forward
passes and no parameter is added. x27_loop.py tested this during TRAINING on a
from-scratch 12-layer model, and its logs are gone; nothing tested it on the
trained checkpoint, which is the only form a deployed model can use.

Reading the answer off the curve:
  CE falls with passes   the checkpoint has unused inference compute, and
                         thinking is worth paying linear time for
  CE rises with passes   it was trained with exactly one pass, so iterative
                         refinement is off-distribution -- what x27 predicted
                         from activation-norm growth

Copy is off in every arm, so this measures compute and never memory.
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_indexvalue import prose  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402


def arm(stream, model, passes):
    model.n_passes = passes
    loop = FastLoop(model, 1, use_graph=True)
    ce = []
    t0 = time.perf_counter()
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=False)
        ce.append(float(-lp[0, int(stream[i + 1])]))
    wall = time.perf_counter() - t0
    mean = sum(ce) / len(ce)
    return {"passes": passes, "ce": round(mean, 4),
            "bpb": round(mean / 0.6931, 4),
            "ms_per_byte": round(wall * 1000 / len(ce), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=4096)
    ap.add_argument("--passes", default="1,2,3,4")
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    a = ap.parse_args()

    ks = [int(x) for x in a.passes.split(",")]
    stream = prose(a.total)
    model = load_model(a.ckpt)
    rows = []
    for k in ks:
        r = arm(stream, model, k)
        rows.append(r)
        print(json.dumps({"stage": "arm", **r}), flush=True)

    base = rows[0]["ce"]
    print(json.dumps({
        "stage": "thinking",
        "bytes": len(stream) - 1,
        "rows": rows,
        "ce_delta_vs_1pass": [round(r["ce"] - base, 4) for r in rows],
        "time_ratio_vs_1pass": [round(r["ms_per_byte"] / rows[0]["ms_per_byte"], 2)
                                for r in rows],
    }), flush=True)


if __name__ == "__main__":
    main()
