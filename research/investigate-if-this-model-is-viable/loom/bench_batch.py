"""Does more work per kernel launch help, or is the loop already saturated?

The reference forward runs 64-byte tiles in a Python loop, so every kernel sees
a 64x128 matmul. Batching independent streams keeps the model's semantics
identical -- each stream has its own bank and its own window -- and only changes
how much work one launch contains. If throughput per position rises, the lever
is occupancy and a grouped single-stream pass is worth retraining for. If it
does not, 18 minutes for a million tokens is the honest floor for this shape.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_paths import longest_document  # noqa: E402
from loomloop_fast import load_model  # noqa: E402

CKPT = "/data/ornith-byte/loom8_v7.pt"


def timed(model, ids):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, bank = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    del logits, bank
    return wall, peak


def main():
    t = 8192
    model = load_model(CKPT)
    doc = longest_document()

    one = torch.tensor([doc[:t]], dtype=torch.long, device="cuda")
    w1, p1 = timed(model, one)

    eight = torch.tensor([doc[i * t:(i + 1) * t] for i in range(8)],
                         dtype=torch.long, device="cuda")
    w8, p8 = timed(model, eight)

    print(json.dumps({
        "stage": "batch", "tile_bytes": t, "positions_one": t,
        "positions_eight": 8 * t,
        "b1_sec": round(w1, 2), "b1_pos_per_s": round(t / w1, 1),
        "b1_peak_gb": round(p1, 3),
        "b8_sec": round(w8, 2), "b8_pos_per_s": round(8 * t / w8, 1),
        "b8_peak_gb": round(p8, 3),
        "throughput_ratio": round((8 * t / w8) / (t / w1), 2),
        "reads": "ratio above 1 means batching raised throughput, so occupancy "
                 "is the lever; 1.0 means the loop is already saturated",
    }), flush=True)


if __name__ == "__main__":
    main()
