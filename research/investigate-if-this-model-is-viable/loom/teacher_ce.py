"""What is the teacher worth on the bytes we train on?

Every training window ships the Ornith-1.5-9B next-byte distribution
(targets.f16, 260 wide) alongside the symbols, and runwide.py keeps only the
symbols. Before building a distillation arm it is worth knowing the ceiling:
the teacher's own cross-entropy on these same bytes is the number a student
can be pulled toward, and the gap to our hard-byte cross-entropy is the
headroom available.

    python teacher_ce.py --split val-full

Reports mean CE of the teacher against the true next byte, its top-1
accuracy, its predictive entropy (how much it hedges), and how much of the
mass sits on the top-1 byte. Pure CPU: mmap plus arithmetic, no GPU.
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val-full")
    ap.add_argument("--root", default="/data/ornith-byte/targets")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--max_positions", type=int, default=0)
    a = ap.parse_args()

    import json as _json
    from pathlib import Path
    root = Path(a.root) / a.split
    man = _json.loads((root / "manifest.json").read_text())
    vocab = man["vocab"]

    seen = 0
    ce_sum = 0.0
    hit = 0
    ent_sum = 0.0
    ptop_sum = 0.0
    for name in man["shards"]:
        d = root / name
        m = _json.loads((d / "manifest.json").read_text())
        n = m["n_positions"]
        tgt = np.memmap(d / "targets.f16", dtype=np.float16, mode="r", shape=(n, vocab))
        nxt = np.memmap(d / "next_symbols.u16", dtype=np.uint16, mode="r", shape=(n,))
        for s in range(0, n, a.chunk):
            e = min(s + a.chunk, n)
            t = np.asarray(tgt[s:e], dtype=np.float32)
            t /= np.maximum(t.sum(axis=-1, keepdims=True), 1e-30)
            y = np.asarray(nxt[s:e], dtype=np.int64)
            ok = y < vocab
            t, y = t[ok], y[ok]
            if not len(y):
                continue
            p_true = t[np.arange(len(y)), y]
            ce_sum += float(-np.log(np.maximum(p_true, 1e-30)).sum())
            hit += int((t.argmax(axis=1) == y).sum())
            ent_sum += float((-(t * np.log(np.maximum(t, 1e-30))).sum(axis=1)).sum())
            ptop_sum += float(t.max(axis=1).sum())
            seen += len(y)
        if a.max_positions and seen >= a.max_positions:
            break

    print(json.dumps({"split": a.split, "positions": seen,
                      "teacher_ce_nats": round(ce_sum / seen, 4),
                      "teacher_bpb": round(ce_sum / seen / np.log(2), 4),
                      "teacher_top1_acc": round(hit / seen, 4),
                      "teacher_entropy_nats": round(ent_sum / seen, 4),
                      "teacher_ptop_mean": round(ptop_sum / seen, 4)}, indent=1))


if __name__ == "__main__":
    main()
