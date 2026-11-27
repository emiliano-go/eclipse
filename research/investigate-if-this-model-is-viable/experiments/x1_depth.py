"""X1 -- can retrieved context pay for a deleted sublayer?

Zero-shot on the trained 48M byte model, no training:

  baseline      loss on a 512-byte target with 256 bytes of context in front
  oracle        context = the 256 bytes that followed the best past match of
                the target's own 4-byte prefix (i.e. what memory would return)
  random        context = 256 bytes from a random distant position
  drop(i)       zero the output of sublayer i (attn or mlp of one block)

If oracle context lowers the loss penalty of dropping a sublayer, memory can
substitute for depth, which is the empirical basis for bank + gates.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from e0_trained_keys import load_model  # noqa: E402

CORPUS = "/data/ornith-byte/corpus/val.txt"
CTX, TGT = 256, 512
N_CHUNKS = 16
MIN_GAP = 256


def oracle_and_random(data, rng):
    """For each seed position, a 4-byte-keyed oracle context and a random one."""
    arr = np.frombuffer(data, np.uint8)
    kk = np.array([int.from_bytes(arr[i:i + 4].tobytes(), "little")
                   for i in range(len(arr) - 4)])
    out = []
    starts = rng.choice(np.arange(MIN_GAP + 1, len(arr) - CTX - TGT - 8, 37), N_CHUNKS)
    for s in starts:
        t = int(s)
        cand = np.arange(0, t - MIN_GAP)
        pos = cand[kk[cand] == kk[t]]
        if len(pos) == 0:
            continue
        o = int(rng.choice(pos))
        r = int(rng.choice(cand))
        if o + CTX + TGT > len(arr) or r + CTX + TGT > len(arr):
            continue
        out.append((
            arr[o:o + CTX].astype(np.int64),
            arr[r:r + CTX].astype(np.int64),
            arr[t:t + TGT].astype(np.int64),
        ))
    return out


def score(model, ctx, tgt, drop=None, dev="cuda"):
    x = torch.tensor(np.concatenate([ctx, tgt]), dtype=torch.long, device=dev)[None]
    handle = None
    if drop is not None:
        mod = getattr(model.blocks[drop[0]], drop[1])
        handle = mod.register_forward_hook(
            lambda m, i, o: torch.zeros_like(o) if not isinstance(o, tuple)
            else (torch.zeros_like(o[0]),) + tuple(o[1:]))
    try:
        with torch.no_grad():
            logits = model(x)
    finally:
        if handle is not None:
            handle.remove()
    y = x[:, CTX:]
    lp = F.cross_entropy(logits[0, CTX - 1:-1].float(), y[0], reduction="mean")
    return float(lp)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:65536]
    model = load_model().to(dev).eval()
    rng = np.random.default_rng(0)
    chunks = oracle_and_random(data, rng)
    print(f"chunks={len(chunks)} (context {CTX} + target {TGT} bytes)")

    base_o = np.mean([score(model, o, t) for o, r, t in chunks])
    base_r = np.mean([score(model, r, t) for o, r, t in chunks])
    print(f"\nintact model: oracle context {base_o:.4f} | random context {base_r:.4f} "
          f"(memory value {base_r - base_o:+.4f} nats/byte)")

    print("\ndropped sublayer      random_ctx   oracle_ctx   penalty(rand)  penalty(oracle)")
    rows = []
    for L in range(12):
        for sub in ("attn", "mlp"):
            dr = np.mean([score(model, r, t, (L, sub)) for o, r, t in chunks])
            do = np.mean([score(model, o, t, (L, sub)) for o, r, t in chunks])
            rows.append((f"L{L:02d}.{sub}", dr, do, dr - base_r, do - base_o))
            print(f"{rows[-1][0]:20s} {dr:10.4f} {do:11.4f} {rows[-1][3]:+14.4f} {rows[-1][4]:+16.4f}")

    pen_r = np.array([x[3] for x in rows]); pen_o = np.array([x[4] for x in rows])
    print(f"\nmean penalty  random {pen_r.mean():+.4f} | oracle {pen_o.mean():+.4f} | "
          f"reduction {100*(1-pen_o.mean()/pen_r.mean()):.1f}%")
    best = np.argsort(pen_r)[:5]
    print("most deletable (random ctx):", [rows[i][0] for i in best])
    print("largest memory compensation:",
          [rows[i][0] for i in np.argsort(pen_r - pen_o)[::-1][:5]])


if __name__ == "__main__":
    main()
