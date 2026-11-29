"""One continuous 1 MB run: does speed stay flat and does recall survive?

Everything measured so far used a trick (a small table on a short stream) or a
paired A/B. This is the literal claim under test: feed 1,048,576 bytes in one
pass and check two things as the context grows.

  1. SPEED -- ms/byte in each 128 KB window across the whole run. Flat means the
     per-byte cost does not care how much has already been read.
  2. ACCURACY -- verbatim needles planted at 1 K / 10 K / 100 K / 500 K / 900 K
     behind the query point, scored at the end of the same run. Surviving means
     the far needles are still retrievable after a megabyte.

Then generation: 256 bytes sampled top-k after the feed, per-byte latency, and
the text itself, so the run also proves the model still writes rather than
degrading into repetition after a long context.

The index is sized for the job: rare retention, 2^22 slots (~105 MB), which is
the load-0.26 configuration the sizing table predicts should hold ~0.87 recall.
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_policy import PolicyIndex, build  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1048576)
    ap.add_argument("--distances", default="1024,10240,102400,512000,900000")
    ap.add_argument("--per_distance", type=int, default=24)
    ap.add_argument("--slots_log2", type=int, default=22)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--window", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stream, queries, recs = build(a.total,
                                 [int(x) for x in a.distances.split(",")],
                                 a.per_distance, a.seed)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    idx = PolicyIndex(a.slots_log2, "rare")
    loop = FastLoop(model, 1, use_graph=True)
    loop.bidx = idx
    print(json.dumps({"stage": "setup", "stream_bytes": len(stream),
                      "needles": len(recs), "index_mb": idx.mb(),
                      "slots": 1 << a.slots_log2}), flush=True)

    qmap = {q: k for q, k in queries}
    got = {}
    windows = []
    t_win = time.perf_counter()
    t_all = t_win
    for i, b in enumerate(stream):
        lp = loop.step([int(b)], copy_on=True)
        k = qmap.get(i)
        if k is not None:
            got[k] = lp[0].clone()
        if (i + 1) % a.window == 0:
            now = time.perf_counter()
            windows.append({"at": i + 1,
                            "ms_per_byte": round((now - t_win) * 1000 / a.window, 3),
                            "rss_mb": round(torch.cuda.memory_reserved() / 1e6, 1)})
            print(json.dumps({"stage": "window", **windows[-1]}), flush=True)
            t_win = now

    total_ms = (time.perf_counter() - t_all) * 1000 / len(stream)

    rows = []
    for k, rec in enumerate(recs):
        lp = got.get(k)
        if lp is None:
            continue
        correct = rec["needle"][8]
        rank = int((lp > lp[correct]).sum().item()) + 1
        rows.append({"want": rec["want"], "rank": rank, "top1": rank == 1})
    by = {}
    for r in rows:
        by.setdefault(r["want"], []).append(r["top1"])
    recall = {str(d): round(sum(v) / len(v), 3) for d, v in sorted(by.items())}

    first = windows[0]["ms_per_byte"]
    last = windows[-1]["ms_per_byte"]
    speeds = [w["ms_per_byte"] for w in windows]

    text = []
    gen_times = []
    cur = int(stream[-1])
    for _ in range(a.gen):
        t0 = time.perf_counter()
        lp = loop.step([cur], copy_on=True)
        gen_times.append((time.perf_counter() - t0) * 1000)
        probs = F.softmax(lp[0] / 0.9, dim=-1)
        top = torch.topk(probs, 16)
        pick = torch.multinomial(top.values, 1)
        cur = int(top.indices[pick])
        text.append(chr(cur) if 32 <= cur < 127 else ".")

    print(json.dumps({
        "stage": "one_megabyte",
        "stream_ms_per_byte": round(total_ms, 3),
        "speed_first_window": first,
        "speed_last_window": last,
        "speed_drift_pct": round((last / first - 1) * 100, 2),
        "speed_min": min(speeds), "speed_max": max(speeds),
        "recall_by_distance": recall,
        "gen_ms_per_byte": round(sum(gen_times) / len(gen_times), 3),
        "sample_text": "".join(text)[:200],
        "reads": "flat speed means drift is inside the window-to-window noise; "
                 "recall holding at 900K means the index survived the whole run",
    }), flush=True)


if __name__ == "__main__":
    main()
