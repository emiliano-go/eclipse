"""Where do the milliseconds go: GPU compute, or per-byte launch overhead?"""
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from loomloop import LoomLoop  # noqa: E402

dev = "cuda"
FLOPS_PER_BYTE = 6 * 3.1e6


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    loop = LoomLoop(model)
    stream = torch.as_tensor(va[0][0])[:1024].tolist()
    lp = None
    for b in stream:
        lp = loop.step(b)
    for _ in range(8):
        lp = loop.step(int(lp.argmax()))

    n = 32
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    for _ in range(n):
        nb = int(lp.argmax())
        lp = loop.step(nb)
    ev1.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1000 / n
    gpu = ev0.elapsed_time(ev1) / n
    print(json.dumps({
        "stage": "time_split",
        "wall_ms_per_byte": round(wall, 2),
        "gpu_busy_ms_per_byte": round(gpu, 2),
        "overhead_ms_per_byte": round(wall - gpu, 2),
        "overhead_share": round((wall - gpu) / wall, 3),
        "theoretical_compute_us": round(FLOPS_PER_BYTE / 15.5e12 * 1e6, 2),
    }), flush=True)

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            nb = int(lp.argmax())
            lp = loop.step(nb)
        torch.cuda.synchronize()
    counts = {e.key: e.count for e in prof.key_averages()}
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
    print(json.dumps({
        "stage": "ops_4_steps",
        "total_ops": sum(counts.values()),
        "ops_per_byte": round(sum(counts.values()) / 4),
        "top_ops": top,
    }), flush=True)


if __name__ == "__main__":
    main()
