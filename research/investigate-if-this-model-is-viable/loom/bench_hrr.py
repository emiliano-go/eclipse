"""Two curves for the fixed-key store: drift with distance, and load.

Distance is measured from the end of the document to the plant. If recall falls
with distance the keys are at fault; if it falls with how many facts were
written, interference is at fault. Only the second is a real limit, because the
first is a property of the construction.

Run: python bench_hrr.py [--d 512,1024] [--mode random,text]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from hrr import CONTEXT, WINDOW, Store

TEXT = "/data/ornith-byte/text/tinystories_v2_train.txt"
CODE = "/home/eclipse/Documents/GitHub/accroresolv/.venv/lib/python3.12/site-packages"
DISTANCES = (64, 128, 256, 512, 1024, 2048, 4096)
COUNTS = (8, 16, 32, 64, 128, 256)


def code_corpus(length: int) -> bytes:
    """Real source from the installed packages, sorted so runs are repeatable."""
    paths = []
    for root, dirs, files in os.walk(CODE):
        dirs.sort()
        paths.extend(os.path.join(root, f) for f in sorted(files) if f.endswith(".py"))
    out = bytearray()
    for p in sorted(paths):
        try:
            with open(p, "rb") as fh:
                out += fh.read()
        except OSError:
            continue
        if len(out) >= length:
            return bytes(out[:length])
    raise SystemExit(f"code corpus reached only {len(out)} of {length} bytes")


def build_doc(mode: str, length: int, context: int, seed: int = 0) -> bytes:
    need = length + context + WINDOW
    if mode == "random":
        g = torch.Generator().manual_seed(seed)
        return bytes(torch.randint(0, 256, (need,), generator=g).tolist())
    if mode == "code":
        return code_corpus(need)
    with open(TEXT, "rb") as fh:
        doc = fh.read(need)
    if len(doc) < need:
        raise SystemExit(f"{TEXT} is shorter than {need} bytes")
    return doc


def plant(doc: bytes, positions, context: int) -> list[tuple[bytes, bytes]]:
    return [(doc[p - context:p], doc[p:p + WINDOW]) for p in positions]


def measure(d: int, mode: str, decay_of, counts, context: int) -> dict:
    L = max(DISTANCES) * 2
    doc = build_doc(mode, L, context)

    # distance curve at a light load, so capacity cannot be the explanation
    spots = [L - dist for dist in DISTANCES]
    facts = plant(doc, spots, context)
    st = Store(d=d, context=context)
    for k, v in facts:
        st.write(k, v)
    by_distance = {}
    for dist, (k, v) in zip(DISTANCES, facts):
        by_distance[dist] = int(st.read(k) == v)
    distinct = len({k for k, _ in facts})

    # capacity curve at a fixed document length
    capacity = {}
    for n in counts:
        spots = [context + i * (L - WINDOW - context) // n for i in range(n)]
        facts = plant(doc, spots, context)
        st = Store(d=d, decay=decay_of(n), context=context)
        for k, v in facts:
            st.write(k, v)
        reads = [st.read(k) for k, _ in facts]
        exact = sum(int(r == v) for r, (_, v) in zip(reads, facts))
        right = sum(sum(a == b for a, b in zip(r, v)) for r, (_, v) in zip(reads, facts))
        entry = {"exact": exact, "of": n, "rate": round(exact / n, 3),
                 "byte_rate": round(right / (n * WINDOW), 3),
                 "distinct_keys": len({k for k, _ in facts})}
        if n == max(counts):
            # distinct strings do not prove orthogonal vectors; measure the keys
            K = torch.stack([st.key(k) for k, _ in facts])
            g = K @ K.t()
            off = g - torch.diag(torch.diagonal(g))
            entry["gram_max"] = round(float(off.abs().max()), 3)
            entry["gram_mean"] = round(float(off.abs().sum() / (n * (n - 1))), 4)
        capacity[n] = entry

    return {"d": d, "mode": mode, "context": context,
            "state_MB": round(d * d * 4 / 2 ** 20, 2),
            "distance": by_distance, "distinct_keys_at_7_facts": distinct,
            "capacity": capacity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", default="512,1024")
    ap.add_argument("--mode", default="random,text")
    ap.add_argument("--counts", default="8,16,32,64,128,256")
    ap.add_argument("--writes", default="additive,forgetting")
    ap.add_argument("--context", type=int, default=CONTEXT,
                    help="bytes of key context; longer keys collide less")
    a = ap.parse_args()

    counts = [int(x) for x in a.counts.split(",")]
    decay = {"additive": lambda n: 0.0, "forgetting": lambda n: 1.0 / n}
    for mode in a.mode.split(","):
        for d in (int(x) for x in a.d.split(",")):
            for name in a.writes.split(","):
                t0 = time.perf_counter()
                row = measure(d, mode, decay[name], counts, a.context)
                row["write"] = name
                row["seconds"] = round(time.perf_counter() - t0, 1)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    sys.exit(main())
