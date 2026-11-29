"""Cached per-byte decode, checked against full recompute, then timed.

The check comes first because a cache that changes the logits measures a
different model. Every position up to 1500 bytes is compared, including the
1024-byte tile boundary where the window commits, then both paths are timed at
512, 1024 and 2048 bytes.
"""
import argparse
import json
import time

import torch

from kvcache import Compiled, Stepper

# Compiled gets 64-byte runs only: one graph per carried width, so a mixed-size
# stream burns dynamo's recompile limit and falls back to eager for good.
ENGINES = (("eager", Stepper, (1, 16, 64)), ("compiled", Compiled, (64,)))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return build(ck, dev), dev


def verify(Cls, m, dev, T=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (1, T + 1), generator=g).to(dev)
    with torch.no_grad():
        ref = m(ids, ids_cpu=ids.cpu())
        if isinstance(ref, tuple):
            ref = ref[0]
        st = Cls(m)
        worst, picks, agree = 0.0, [], 0
        for i in range(T + 1):
            lg = st.byte(ids[:, i:i + 1])[0, -1].float()
            b = ref[0, i].float()
            d = float((lg - b).abs().max())
            worst = max(worst, d)
            agree += int(int(lg.argmax()) == int(b.argmax()))
            if i in (1, 37, 512, 1023, 1024, 1025, T):
                picks.append({"pos": i, "absdiff": round(d, 8)})
    return {"max_absdiff": worst, "argmax_agree": round(agree / (T + 1), 4),
            "positions": picks}


def verify_chunk(Cls, m, dev, T=1500, k=64, seed=0):
    """Chunked stepping must equal a full prefill at every position.

    The band guard in Stepper.byte only proves the *first* row of a call sees
    far enough back; the rows after it are the ones _attn_mask would anchor
    differently. So this walks the whole prefix in chunks and compares.
    """
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (1, T + 1), generator=g).to(dev)
    with torch.no_grad():
        ref = m(ids, ids_cpu=ids.cpu())
        if isinstance(ref, tuple):
            ref = ref[0]
        st = Cls(m)
        worst, agree, calls = 0.0, 0, 0
        i = 0
        while i <= T:
            j = min(T + 1, i + k)
            lg = st.chunk(ids[:, i:j])[0].float()
            b = ref[0, i:j].float()
            worst = max(worst, float((lg - b).abs().max()))
            agree += int((lg.argmax(-1) == b.argmax(-1)).sum())
            calls += 1
            i = j
    return {"chunk": k, "calls": calls, "max_absdiff": worst,
            "argmax_agree": round(agree / (T + 1), 4)}


def per_call(fn, reps, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def state_mb(st):
    """Carried keys and values in MB, whichever shape the engine keeps."""
    k = st.k
    if isinstance(k, list):
        n = 2 * sum(0 if x is None else x.numel() for x in k)
    else:
        n = 0 if k is None else k.numel() + st.v.numel()
    return n * 4 / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--ctx", default="512,1024,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--verify_only", action="store_true")
    a = ap.parse_args()

    m, dev = load(a.ckpt)
    print(json.dumps({"event": "loaded", "params": sum(p.numel() for p in m.parameters()),
                      "tile": m.tile, "layers": len(m.blocks), "dev": dev}))

    for name, Cls, chunks in ENGINES:
        if 1 in chunks:
            v = verify(Cls, m, dev)
            print(json.dumps({"event": "verify", "engine": name, **v}))
            if v["max_absdiff"] > 2e-3 or v["argmax_agree"] < 1.0:
                print(json.dumps({"event": "cache_rejected", "engine": name,
                                  "why": "logits differ from a full prefill; timings would measure another model"}))
                return
        for k in (16, 64):
            if k not in chunks:
                continue
            vc = verify_chunk(Cls, m, dev, k=k)
            print(json.dumps({"event": "verify_chunk", "engine": name, **vc}))
            if vc["max_absdiff"] > 2e-3 or vc["argmax_agree"] < 1.0:
                print(json.dumps({"event": "chunk_rejected", "engine": name, "chunk": k,
                                  "why": "rows past the first in a call see too far back"}))
                return
    if a.verify_only:
        return

    g = torch.Generator().manual_seed(1)
    for L in [int(x) for x in a.ctx.split(",")]:
        ids = torch.randint(0, 256, (1, L + 128), generator=g).to(dev)
        head = ids[:, :L]
        with torch.no_grad():
            rec = per_call(lambda: m(head, ids_cpu=head.cpu()), a.reps)
        print(json.dumps({"event": "recompute", "ctx": L,
                          "ms_per_byte": round(rec * 1e3, 4),
                          "Bps": round(1 / rec, 1)}))
        for name, Cls, chunks in ENGINES:
            for k in chunks:
                st = Cls(m)
                st.chunk(head)                   # primes L bytes, splitting at band edges
                nxt = L
                fn = lambda st=st, nxt=nxt, k=k: st.chunk(ids[:, nxt:nxt + k])
                ms = per_call(fn, a.reps) / k
                print(json.dumps({
                    "event": "decode", "engine": name, "chunk": k, "ctx": L,
                    "ms_per_byte": round(ms * 1e3, 4),
                    "Bps": round(1 / ms, 1),
                    "x_recompute": round(rec / ms, 1),
                    "state_MB": round(state_mb(st), 2),
                }))


if __name__ == "__main__":
    main()
