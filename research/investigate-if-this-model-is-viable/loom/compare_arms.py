"""Compare training logs at equal bytes and at equal wall clock.

Every arm writes one JSON object per line: a train record every fifty steps and
an eval record every eval_every steps. Both carry the step, and the bytes seen
is the step times effective_bytes_per_step, which is fixed per arm, so equal
bytes is an exact comparison rather than an interpolation over a noisy counter.
Equal wall clock is not, because the arms move at different speeds, so the
val_ce at a given second is read off the step-wise series.
"""
import argparse
import json


def load(path):
    init = None
    train = []
    evals = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            st = r.get("stage")
            if st == "init":
                init = r
            elif st == "train":
                train.append(r)
            elif st == "eval":
                evals.append(r)
            elif st == "final" and "val_ce" in r:
                # The final record carries the last evaluation the arm made, and
                # without it a short arm has too few points to compare at all.
                evals.append(r)
    if init is None:
        raise SystemExit(f"{path}: no init record")
    per_step = init["effective_bytes_per_step"] / 2 ** 20
    for r in evals:
        r["mb"] = r["step"] * per_step
    for r in train:
        r["mb"] = r["step"] * per_step
    return {"path": path, "init": init, "train": train, "evals": evals}


def at_mb(arm, mb):
    """Linear interpolation of val_ce over bytes seen; None outside the range."""
    pts = [(e["mb"], e["val_ce"]) for e in arm["evals"]]
    if not pts or mb < pts[0][0] or mb > pts[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= mb <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (mb - x0) / (x1 - x0)
    return pts[-1][1]


def at_s(arm, s):
    pts = [(e["elapsed_s"], e["val_ce"]) for e in arm["evals"]]
    if not pts or s < pts[0][0] or s > pts[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= s <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (s - x0) / (x1 - x0)
    return pts[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--label", nargs="*", default=None)
    args = ap.parse_args()
    arms = [load(p) for p in args.log]
    labels = args.label or [a["init"]["arm"] for a in arms]
    for lab, a in zip(labels, arms):
        kb = [r["kb_per_s"] for r in a["train"]]
        kb.sort()
        med = kb[len(kb) // 2] if kb else 0.0
        print(f"{lab:>8}  params {a['init']['params']:>10,}  "
              f"median {med:6.1f} KB/s  steps {a['train'][-1]['step']:>6,}  "
              f"seen {a['train'][-1]['mb']:7.1f} MB  "
              f"last val {a['evals'][-1]['val_ce']:.4f}")
    print()

    lo = max(min(e["mb"] for e in a["evals"]) for a in arms)
    hi = min(a["evals"][-1]["mb"] for a in arms)
    if hi > lo:
        grid = [lo + (hi - lo) * i / 6 for i in range(7)]
        print("equal bytes")
        print("     MB  " + "  ".join(f"{l:>8}" for l in labels))
        for mb in grid:
            row = [at_mb(a, mb) for a in arms]
            print(f"{mb:7.1f}  " + "  ".join(
                f"{v:8.4f}" if v is not None else f"{'-':>8}" for v in row))
    else:
        print("equal bytes: no overlapping range")
    print()

    lo = max(min(e["elapsed_s"] for e in a["evals"]) for a in arms)
    hi = min(a["evals"][-1]["elapsed_s"] for a in arms)
    if hi > lo:
        grid = [lo + (hi - lo) * i / 6 for i in range(7)]
        print("equal wall clock")
        print("      s  " + "  ".join(f"{l:>8}" for l in labels))
        for s in grid:
            row = [at_s(a, s) for a in arms]
            print(f"{s:7.0f}  " + "  ".join(
                f"{v:8.4f}" if v is not None else f"{'-':>8}" for v in row))


if __name__ == "__main__":
    main()
