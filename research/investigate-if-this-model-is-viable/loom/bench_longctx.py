"""Real long-context prefill: time, peak memory and loss at 1 MiB and 4 MiB.

The 4 MiB figure so far has been a projection from a 65,536-byte run, and a
projection assumes the forward can hold the sequence at all. It cannot: the
reference path concatenates every tile's hidden state and materialises logits
for the whole stream, which at 65,536 bytes is already 550 MB and grows linearly.
Two different claims were being conflated, throughput and feasibility.

This measures feasibility. Each block is scored through the sink hook and
released, so live memory is one block plus the index tables rather than the
sequence, and the loss is accumulated as the stream goes by. What it produces is
a real end-to-end number for a real length, not an extrapolation.

The stream is the val documents cycled to the requested length. Timing and peak
memory from it are meaningful; the loss is not a quality measurement, because a
cycled stream repeats itself and gets easier the longer it runs. Loss here is a
sanity check that the forward is computing something, and it is compared against
the same-length reference only when one is run.
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402

CKPT = "/data/ornith-byte/loom8_v7.pt"


def documents():
    """Contiguous runs of val-full, longest first."""
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        if any(int(b) == 257 for b in row[1:]):
            cur.extend(int(b) for b in row)
            runs.append(cur)
            cur = []
        else:
            cur.extend(int(b) for b in row)
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs


def build(runs, n):
    stream, i = [], 0
    while len(stream) < n:
        stream.extend(runs[i % len(runs)])
        i += 1
    return stream[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=1048576)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--ce_bytes", type=int, default=0,
                    help="score only the first N bytes, so two stream lengths "
                         "can be compared on the same text")
    ap.add_argument("--segments", type=int, default=0,
                    help="report loss per equal slice, to separate a stream that "
                         "is merely harder from one the model forgets as it goes")
    args = ap.parse_args()

    runs = documents()
    total = sum(len(r) for r in runs)
    n = min(args.bytes, len(runs[0]) * 4096)
    stream = build(runs, n)
    print(f"docs {len(runs)}, contiguous bytes available {total}, "
          f"requested {n}, cycles {n / total:.2f}", flush=True)

    model = load_model(CKPT)
    model.use_index = False
    model.tile = args.tile
    dev = next(model.parameters()).device
    ids = torch.tensor([stream], dtype=torch.long, device=dev)

    for _ in range(args.warmup):
        with torch.no_grad():
            model(ids, sink=lambda *a: None)
    torch.cuda.synchronize()

    best, worst_peak = None, 0.0
    nseg = args.segments or 1
    width = max(1, n // nseg)
    for _ in range(args.reps):
        acc = [0.0, 0]
        seg = [[0.0, 0] for _ in range(nseg)]

        def sink(t0, t1, logits):
            # this block cannot see its own next byte, so scoring across the
            # boundary is legitimate and keeps every position covered except the
            # stream's last one
            hi = min(t1 + 1, n, args.ce_bytes or n)
            tg = ids[0, t0 + 1:hi]
            if tg.numel() == 0:
                return
            lp = torch.log_softmax(logits[0, :tg.numel()].float(), dim=-1)
            loss = -lp.gather(-1, tg[:, None]).squeeze(-1)
            acc[0] += float(loss.sum())
            acc[1] += int(tg.numel())
            # one segment per slice of the stream, weighted by positions
            pos = torch.arange(t0 + 1, hi, device=loss.device)
            b = (pos // width).clamp(0, nseg - 1)
            for s in torch.unique(b).tolist():
                m = b == s
                seg[s][0] += float(loss[m].sum())
                seg[s][1] += int(m.sum())

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(ids, sink=sink)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e6
        worst_peak = max(worst_peak, peak)
        best = dt if best is None else min(best, dt)
        print(f"  bytes {n} tile {args.tile} sec {dt:.2f} "
              f"ms_per_byte {1000 * dt / n:.4f} peak_mb {peak:.1f} "
              f"ce {acc[0] / acc[1]:.6f} scored {acc[1]}", flush=True)
        if args.segments:
            print("  loss by slice (" + str(nseg) + "): " + " ".join(
                f"{s[0] / s[1]:.4f}" if s[1] else "-" for s in seg), flush=True)

    print(f"RESULT bytes {n} tile {args.tile} best_sec {best:.2f} "
          f"ms_per_byte {1000 * best / n:.4f} peak_mb {worst_peak:.1f}", flush=True)
    print(f"extrapolated 4MiB sec {1000 * best / n * 4194304 / 1000:.1f}", flush=True)


if __name__ == "__main__":
    main()
