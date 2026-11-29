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
import sys
import time

import torch

from hrr import CONTEXT, WINDOW, Store

TEXT = "/data/ornith-byte/text/tinystories_v2_train.txt"
DISTANCES = (64, 128, 256, 512, 1024, 2048, 4096)
COUNTS = (8, 16, 32, 64, 128, 256)


def build_doc(mode: str, length: int, seed: int = 0) -> bytes:
    if mode == "random":
        g = torch.Generator().manual_seed(seed)
        return bytes(torch.randint(0, 256, (length,), generator=g).tolist())
    with open(TEXT, "rb") as fh:
        doc = fh.read(length + CONTEXT + WINDOW)
    if len(doc) < length:
        raise SystemExit(f"{TEXT} is shorter than {length} bytes")
    return doc


def plant(doc: bytes, positions) -> list[tuple[bytes, bytes]]:
    return [(doc[p - CONTEXT:p], doc[p:p + WINDOW]) for p in positions]


def measure(d: int, mode: str, decay_of) -> dict:
    L = max(DISTANCES) * 2
    doc = build_doc(mode, L)

    # distance curve at a light load, so capacity cannot be the explanation
    spots = [L - dist for dist in DISTANCES]
    facts = plant(doc, spots)
    st = Store(d=d)
    for k, v in facts:
        st.write(k, v)
    by_distance = {}
    for dist, (k, v) in zip(DISTANCES, facts):
        by_distance[dist] = int(st.read(k) == v)
    distinct = len({k for k, _ in facts})

    # capacity curve at a fixed document length
    capacity = {}
    for n in COUNTS:
        spots = [CONTEXT + i * (L - WINDOW - CONTEXT) // n for i in range(n)]
        facts = plant(doc, spots)
        st = Store(d=d, decay=decay_of(n))
        for k, v in facts:
            st.write(k, v)
        hits = sum(int(st.read(k) == v) for k, v in facts)
        capacity[n] = {"exact": hits, "of": n,
                       "rate": round(hits / n, 3),
                       "distinct_keys": len({k for k, _ in facts})}

    return {"d": d, "mode": mode, "state_MB": round(d * d * 4 / 2 ** 20, 2),
            "distance": by_distance, "distinct_keys_at_7_facts": distinct,
            "capacity": capacity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", default="512,1024")
    ap.add_argument("--mode", default="random,text")
    a = ap.parse_args()

    for mode in a.mode.split(","):
        for d in (int(x) for x in a.d.split(",")):
            for name, decay_of in (("additive", lambda n: 0.0),
                                   ("forgetting", lambda n: 1.0 / n)):
                t0 = time.perf_counter()
                row = measure(d, mode, decay_of)
                row["write"] = name
                row["seconds"] = round(time.perf_counter() - t0, 1)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    sys.exit(main())
