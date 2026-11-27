"""X37 -- does the model actually USE distance? A paired copy test.

For each distance D we build two streams of the same length:

  A: filler ... [phrase P] ... (D tokens) ... [phrase P]   <- P seen before
  B: filler ... [other]  ... (D tokens) ... [phrase P]     <- P never seen

and measure the cross-entropy of the same final phrase in both. If the model can
reach back D tokens, CE_A must be lower than CE_B. The difference is the amount
of memory actually used. D = 0 is a sanity control: the phrase is seen
immediately before, so any model must benefit.

The window is 2W = 128 tokens. Anything above that is invisible to attention,
and the test measures exactly that boundary.
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from x26_decode import Decoder  # noqa: E402
from x36_longctx import OnFlyRoPE, chunk_step  # noqa: E402


def build_stream(ds, length, phrase, place_at, put_phrase):
    """Filler of `length` tokens with an optional copy of `phrase` at `place_at`."""
    buf = []
    i = 0
    while len(buf) < length:
        s = torch.as_tensor(ds[i % len(ds)][0])
        buf.append(s)
        i += 1
    stream = torch.cat(buf)[:length + 1].clone()  # +1 so the last target exists
    if put_phrase:
        stream[place_at:place_at + len(phrase)] = phrase
    return stream


def ce_on_span(model, stream, start, end, dev, chunk=1024):
    """Cross-entropy of positions [start, end) given the whole preceding stream."""
    stream = stream.to(dev)
    model.reset()
    total = 0.0
    n = 0
    done = 0
    while done < end:
        step = min(chunk, end - done)
        x = model.emb(stream[done:done + step][None])
        pos = torch.arange(done, done + step, device=dev)
        lg = chunk_step(model, x, pos, done)
        lo = max(start - done, 0)
        hi = step
        if hi > lo:
            tgt = stream[done + lo + 1:done + hi + 1]
            if len(tgt) == (hi - lo) and (hi - lo) > 0:
                total += float(F.cross_entropy(
                    lg[:, lo:hi].reshape(-1, 260), tgt.reshape(-1), reduction="sum"))
                n += (hi - lo)
        done += step
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", nargs="+", type=int, default=[0, 128, 1024, 16384, 262144, 1048576])
    ap.add_argument("--ckpt", default="/data/ornith-byte/x36_win.pt")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    ds = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)

    # a distinctive 64-byte phrase taken verbatim from the corpus
    phrase = torch.as_tensor(ds[7][0])[:64].clone()
    print(json.dumps({"phrase_head": phrase[:12].tolist()}), flush=True)

    model = Decoder("window").to(dev)
    for blk in model.blocks:
        blk.attn.rope = OnFlyRoPE(blk.attn.head_dim).to(dev)
    ck = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = []
    with torch.no_grad():
        for D in a.distances:
            # where the second (measured) copy sits
            at = D + 128
            length = at + 64
            s_with = build_stream(ds, length, phrase, 64, True) if D > 0 else \
                build_stream(ds, length, phrase, at - 64, True)
            s_without = build_stream(ds, length, phrase, 0, False)
            ce_with = ce_on_span(model, s_with, at, at + 64, dev)
            ce_without = ce_on_span(model, s_without, at, at + 64, dev)
            rows.append({"distance": D, "ce_with_copy": round(ce_with, 4),
                         "ce_without": round(ce_without, 4),
                         "delta": round(ce_without - ce_with, 4)})
            print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"summary": rows}))


if __name__ == "__main__":
    main()
