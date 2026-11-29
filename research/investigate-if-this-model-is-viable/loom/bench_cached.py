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

from kvcache import Stepper


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return build(ck, dev), dev


def verify(m, dev, T=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (1, T + 1), generator=g).to(dev)
    with torch.no_grad():
        ref = m(ids, ids_cpu=ids.cpu())
        if isinstance(ref, tuple):
            ref = ref[0]
        st = Stepper(m)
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


def per_call(fn, reps, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--ctx", default="512,1024,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prime", type=int, default=16, help="bytes timed after priming")
    ap.add_argument("--verify_only", action="store_true")
    a = ap.parse_args()

    m, dev = load(a.ckpt)
    print(json.dumps({"event": "loaded", "params": sum(p.numel() for p in m.parameters()),
                      "tile": m.tile, "layers": len(m.blocks), "dev": dev}))

    v = verify(m, dev)
    print(json.dumps({"event": "verify", **v}))
    if v["max_absdiff"] > 2e-3 or v["argmax_agree"] < 1.0:
        print(json.dumps({"event": "cache_rejected",
                          "why": "logits differ from a full prefill; timings would measure another model"}))
        return
    if a.verify_only:
        return

    g = torch.Generator().manual_seed(1)
    for L in [int(x) for x in a.ctx.split(",")]:
        ids = torch.randint(0, 256, (1, L + a.prime + 1), generator=g).to(dev)
        head = ids[:, :L]
        with torch.no_grad():
            rec = per_call(lambda: m(head, ids_cpu=head.cpu()), a.reps)
            st = Stepper(m)
            for i in range(L):
                st.byte(ids[:, i:i + 1])
            nxt = L
            cache = per_call(lambda: st.byte(ids[:, nxt:nxt + 1]), a.reps)
            t0 = time.perf_counter()
            for i in range(L, L + a.prime):
                st.byte(ids[:, i:i + 1])
            torch.cuda.synchronize()
            cache2 = (time.perf_counter() - t0) / a.prime
        keys = sum(0 if k is None else k.numel() for k in st.k)
        print(json.dumps({
            "event": "decode", "ctx": L,
            "recompute_ms": round(rec * 1e3, 3),
            "cached_ms": round(min(cache, cache2) * 1e3, 3),
            "cached_ms_steady": round(cache2 * 1e3, 3),
            "speedup": round(rec / min(cache, cache2), 1),
            "recompute_Bps": round(1 / rec, 1),
            "cached_Bps": round(1 / min(cache, cache2), 1),
            "state_MB": round(keys * 4 / 2**20, 1),
        }))


if __name__ == "__main__":
    main()
