"""How far back can the model copy from?

A story-text target leaks: 63 bytes of prose already predict the next byte, so
accuracy stays high at any distance and measures English, not reach. The target
here is a digit. The training corpus holds a few dozen digits in 536 MB, so a
digit cannot be guessed; it can only be copied from the earlier copy of the
sentence. Gap zero is the gate: if the model does not copy there, the bench is
broken, not the model.

Three arms make the training effect visible:

  as trained     the reach it was trained with
  wide mask      the same weights with a wider mask, no training on it
  trained wide   weights that have seen repeats inside that mask

GATE: accuracy at gap zero must be near 1.0 before any curve is read. Three
designs have failed it. Story-text targets leak, because 63 bytes of prose
already predict the next byte. Digit targets are unmeasurable, because this
checkpoint assigns about 4e-5 of its mass to a digit and can never emit one.
Lowercase targets reach only 0.125 at gap zero, because the synthetic sentence
is out of distribution. The design that should pass is lift over an ablated
source: same in-distribution text, with and without the distant copy.
"""
import argparse
import json

import numpy as np
import torch

TEXT = "/data/ornith-byte/text/tinystories_v2_train.txt"
BASE = b"The calibration code for Novak is "
GAPS = (0, 64, 128, 192, 256, 384, 512, 768)


def build_rows(raw, rng, seq, gap, n):
    """n rows: the fact with its code, `gap` of filler, then the fact without it."""
    rows = np.empty((n, seq), dtype=np.uint8)
    want = np.empty(n, dtype=np.int64)
    head = seq - len(BASE) - gap - len(BASE) - 8
    if head < 0:
        raise SystemExit(f"gap {gap} does not fit in {seq} bytes")
    for i in range(n):
        code = bytes(rng.integers(ord("a"), ord("z") + 1, 8, dtype=np.uint8))
        fact = BASE + code
        filler = int(rng.integers(0, len(raw) - seq))
        row = np.empty(seq, dtype=np.uint8)
        row[:head] = np.frombuffer(raw[filler:filler + head], dtype=np.uint8)
        row[head:head + len(fact)] = np.frombuffer(fact, dtype=np.uint8)
        pad_from = head + len(fact)
        if gap:
            row[pad_from:pad_from + gap] = np.frombuffer(
                raw[filler:filler + gap], dtype=np.uint8)
        row[-(len(BASE)):] = np.frombuffer(BASE, dtype=np.uint8)
        rows[i] = row
        want[i] = code[0]
    return rows, want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--window", type=int, default=0,
                    help="override attention reach; 0 keeps what the checkpoint has")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--gaps", default=",".join(str(g) for g in GAPS))
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    from say import build
    model = build(ck, "cuda")
    if a.window:
        for blk in model.blocks:
            blk.window = a.window
    model.eval()

    with open(TEXT, "rb") as fh:
        raw = fh.read(4 << 20)
    rng = np.random.default_rng(0)

    out = []
    for gap in [int(x) for x in a.gaps.split(",")]:
        rows, want = build_rows(raw, rng, a.seq, gap, a.rows)
        ids = torch.as_tensor(rows.astype(np.int64)).to("cuda")
        with torch.no_grad():
            lg = model(ids, ids_cpu=ids.cpu())
        lg = lg[0] if isinstance(lg, tuple) else lg
        pred = lg[:, -1].argmax(-1).cpu().numpy()
        prob = torch.softmax(lg[:, -1].float(), -1)
        p_want = prob.gather(1, torch.as_tensor(want).to("cuda")[:, None])
        hits = int((pred == want).sum())
        out.append({"gap": gap, "reach_needed": len(BASE) + gap,
                    "acc": round(hits / a.rows, 4), "hits": hits,
                    "p_want": round(float(p_want.mean()), 6), "n": a.rows})

    print(json.dumps({"ckpt": a.ckpt, "window": a.window or "as trained",
                      "seq": a.seq, "gaps": out}))


main()
