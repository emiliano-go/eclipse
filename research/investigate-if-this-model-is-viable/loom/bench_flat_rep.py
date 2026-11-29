"""Is the 256 KB cost real, or machine drift? Paired repeated measurement.

The single-window run cannot separate "cost grows with context" from "the
machine got slower during the window". Two defences here:

1. PAIRED design. Every repeat measures a 4 KB control and a 256 KB probe
   back to back, alternating order so slow drift cancels in the ratio rather
   than being attributed to context. Context is the only thing that differs
   within a pair.
2. REPEATS. Report median and range of the paired ratio, not one window.

A third arm isolates the one remaining context-dependent mechanism that fixed
sizes do not remove: ByteIndex occupancy changing gather/scatter access
patterns. It is measured with copy disabled, so the index is not exercised at
all. Note the table saturates at 2^16 stores (~64 KB of input), so an
occupancy effect must appear BELOW 64 KB and then flatten; one that keeps
rising past it is not occupancy.
"""
import argparse
import json
import statistics as st
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


def measure(model, docs, ctx, window, copy_on=True):
    """Fresh loop per measurement: no carry-over between arms."""
    loop = FastLoop(model, 1, use_graph=True)
    t0 = time.perf_counter()
    for t in range(ctx - window):
        loop.step([docs[(t // 1024) % len(docs)][t % 1024]], copy_on=copy_on)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for t in range(ctx - window, ctx):
        loop.step([docs[(t // 1024) % len(docs)][t % 1024]], copy_on=copy_on)
    torch.cuda.synchronize()
    el = time.perf_counter() - start
    return el * 1000.0 / window, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--nocopy_repeats", type=int, default=1)
    ap.add_argument("--probe", type=int, default=262144)
    ap.add_argument("--control", type=int, default=4096)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--control_window", type=int, default=512)
    ap.add_argument("--endpoint", type=int, default=1048576)
    ap.add_argument("--skip_endpoint", action="store_true")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(6)]
    model = load_model()

    rows = []
    for r in range(a.repeats):
        if r % 2 == 0:
            c, _ = measure(model, docs, a.control, a.control_window)
            p, _ = measure(model, docs, a.probe, a.window)
        else:
            p, _ = measure(model, docs, a.probe, a.window)
            c, _ = measure(model, docs, a.control, a.control_window)
        rows.append({"repeat": r, "control_ms": round(c, 3),
                     "probe_ms": round(p, 3), "ratio": round(p / c, 4)})
        print(json.dumps({"stage": "repeat", **rows[-1]}), flush=True)

    ctrl = [x["control_ms"] for x in rows]
    probe = [x["probe_ms"] for x in rows]
    ratio = [x["ratio"] for x in rows]
    print(json.dumps({
        "stage": "summary",
        "probe_ctx": a.probe, "control_ctx": a.control,
        "repeats": a.repeats,
        "control_median": round(st.median(ctrl), 3),
        "probe_median": round(st.median(probe), 3),
        "ratio_median": round(st.median(ratio), 4),
        "ratio_min": round(min(ratio), 4),
        "ratio_max": round(max(ratio), 4),
        "verdict": ("flat: ratio covers 1.0" if min(ratio) <= 1.0 <= max(ratio)
                    else "context-dependent cost: ratio stays above 1.0"),
    }), flush=True)

    nc = []
    for r in range(a.nocopy_repeats):
        c, _ = measure(model, docs, a.control, a.control_window, copy_on=False)
        p, _ = measure(model, docs, a.probe, a.window, copy_on=False)
        nc.append(round(p / c, 4))
        print(json.dumps({"stage": "nocopy", "repeat": r,
                          "control_ms": round(c, 3), "probe_ms": round(p, 3),
                          "ratio": nc[-1]}), flush=True)
    if nc:
        print(json.dumps({"stage": "nocopy_summary", "ratio_median":
                          round(st.median(nc), 4), "ratios": nc,
                          "reads": "if this is ~1.0 while the index-on ratio "
                                   "is not, the index is the mechanism"}),
              flush=True)

    if not a.skip_endpoint:
        e, wall = measure(model, docs, a.endpoint, a.window)
        print(json.dumps({"stage": "endpoint", "ctx": a.endpoint,
                          "ms_per_byte": round(e, 3),
                          "wall_s": round(wall, 1)}), flush=True)
        c, _ = measure(model, docs, a.control, a.control_window)
        print(json.dumps({"stage": "control_at_end", "control_ms": round(c, 3),
                          "reads": "if 4 KB also slowed by now, the drift is "
                                   "machine state, not context"}), flush=True)


if __name__ == "__main__":
    main()

