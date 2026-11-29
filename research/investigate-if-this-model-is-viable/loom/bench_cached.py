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


def verify_chunk(m, dev, T=1500, k=64, seed=0):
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
        st = Stepper(m)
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

    v = verify(m, dev)
    print(json.dumps({"event": "verify", **v}))
    if v["max_absdiff"] > 2e-3 or v["argmax_agree"] < 1.0:
        print(json.dumps({"event": "cache_rejected",
                          "why": "logits differ from a full prefill; timings would measure another model"}))
        return
    for k in (16, 64):
        vc = verify_chunk(m, dev, k=k)
        print(json.dumps({"event": "verify_chunk", **vc}))
        if vc["max_absdiff"] > 2e-3 or vc["argmax_agree"] < 1.0:
            print(json.dumps({"event": "chunk_rejected", "chunk": k,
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
        row = {"event": "decode", "ctx": L,
               "recompute_ms": round(rec * 1e3, 3),
               "recompute_Bps": round(1 / rec, 1)}
        for k in (1, 16, 64):
            st = Stepper(m)
            st.chunk(head)                       # primes L bytes, splitting at band edges
            nxt = L
            fn = lambda st=st, nxt=nxt, k=k: st.chunk(ids[:, nxt:nxt + k])
            ms = per_call(fn, a.reps) / k
            row[f"chunk{k}_ms"] = round(ms * 1e3, 3)
            row[f"chunk{k}_Bps"] = round(1 / ms, 1)
            row[f"chunk{k}_x"] = round(rec / ms, 1)
            if k == 64:
                row["state_MB"] = round(sum(0 if x is None else x.numel()
                                            for x in st.k) * 4 / 2 ** 20, 1)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
