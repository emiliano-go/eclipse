"""Is the cost really flat? Stream one byte at a time up to 1M of context.

State is O(1) by construction (192-slot KV ring, 64-slot bank, d x d delta
memories, fixed hash table, 16-byte byte tail), so the claim is that ms/byte
does not grow with context. This measures it instead of asserting it: one
continuous stream up to --total bytes, with a timed window at each checkpoint,
plus RSS and CUDA allocations at every checkpoint so a hidden growth shows up.
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024, 1)
    return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1_048_576)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--marks", default="4096,16384,65536,262144,1048576")
    ap.add_argument("--graph", action="store_true", default=True)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(6)]
    model = load_model()
    loop = FastLoop(model, 1, use_graph=a.graph)
    marks = sorted(int(x) for x in a.marks.split(","))

    rows, t, t0 = [], 0, time.perf_counter()
    gpu0 = torch.cuda.memory_allocated() / 1e6
    while t < a.total:
        up = [m for m in marks if m > t]
        stop = min(up[0], a.total) if up else a.total
        start = t
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        while t < stop:
            b = docs[(t // 1024) % len(docs)][t % 1024]
            loop.step([b])
            t += 1
        torch.cuda.synchronize()
        el = time.perf_counter() - w0
        rows.append({"context": t,
                     "ms_per_byte": round(el * 1000 / max(1, t - start), 2),
                     "rss_mb": rss_mb(),
                     "gpu_mb": round(torch.cuda.memory_allocated() / 1e6, 1)})
        print(json.dumps({"stage": "mark", **rows[-1]}), flush=True)

    print(json.dumps({"stage": "done", "total": t,
                      "wall_s": round(time.perf_counter() - t0, 1),
                      "gpu_growth_mb": round(torch.cuda.memory_allocated() / 1e6 - gpu0, 1),
                      "rows": rows}), flush=True)


if __name__ == "__main__":
    main()
