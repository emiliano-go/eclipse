"""Separate kernel time from launch starvation."""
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


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    loop = LoomLoop(model)
    lp = None
    for b in torch.as_tensor(va[0][0])[:256].tolist():
        lp = loop.step(b)
    for _ in range(8):
        lp = loop.step(int(lp.argmax()))

    from torch.profiler import ProfilerActivity, profile
    N = 8
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(N):
            nb = int(lp.argmax())
            lp = loop.step(nb)
        torch.cuda.synchronize()

    dev_us = 0.0
    kernels = 0
    rows = []
    for e in prof.key_averages():
        if e.self_device_time_total > 0:
            dev_us += e.self_device_time_total
            kernels += e.count
            rows.append((round(e.self_device_time_total / N / 1000, 3), e.count // N, e.key[:70]))
    rows.sort(reverse=True)
    print(json.dumps({
        "stage": "kernel_split",
        "kernels_per_byte": round(kernels / N),
        "kernel_time_ms_per_byte": round(dev_us / N / 1000, 2),
        "avg_kernel_us": round(dev_us / max(1, kernels), 1),
    }), flush=True)
    for r in rows[:12]:
        print(json.dumps({"ms_per_byte": r[0], "per_byte_count": r[1], "kernel": r[2]}), flush=True)


if __name__ == "__main__":
    main()
