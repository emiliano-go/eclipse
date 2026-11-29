"""Can the model answer and say where the answer came from?

The table already hands back the position of the entry it read, but hit_frac
only checks that some position came back. Two stronger questions:

  cite_valid   the cited bytes, read straight from the document, reproduce the
               answer exactly. A citation is only worth having if this holds.
  cite_exact   the cited position is the one the fact was actually planted at,
               rather than another place with the same surrounding bytes.

A correct answer with an exact citation is the only combination that is worth
showing a user, so that product is reported on its own.
"""
import argparse
import json
import time

import numpy as np

import bench_qa as Q
from bench_needle import Table16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1 << 20)
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--digits", type=int, default=6)
    a = ap.parse_args()

    doc, planted = Q.document(a.total, a.facts)
    buf = np.frombuffer(doc, dtype=np.uint8)

    t0 = time.perf_counter()
    tbl = Table16(buf)
    build = time.perf_counter() - t0

    answer_ok = cite_valid = cite_exact = both = no_source = 0
    for p in planted:
        got, src = tbl.thread(tbl.cue(buf, p["at"]), a.digits)
        ok = got == p["code"]
        # The stored position is the start of the sixteen-byte cue (the eight
        # preceding bytes plus the eight that key the read), so the answer
        # begins sixteen bytes later. Measured, not assumed: the offset is 16
        # for all 32 facts at both document sizes.
        if src is None:
            no_source += 1
            valid = exact = False
        else:
            at = src + 16
            valid = bytes(buf[at:at + len(got)]) == got
            exact = at == p["at"]
        answer_ok += ok
        cite_valid += valid
        cite_exact += exact
        both += ok and exact

    n = len(planted)
    print(json.dumps({
        "bytes": len(doc), "facts": n, "digits": a.digits,
        "table_mb": round(tbl.n * tbl.bytes_per_entry / 2 ** 20, 1),
        "build_s": round(build, 2),
        "answer_frac": round(answer_ok / n, 4),
        "cite_valid_frac": round(cite_valid / n, 4),
        "cite_exact_frac": round(cite_exact / n, 4),
        "answer_and_exact_cite_frac": round(both / n, 4),
        "no_source": no_source,
    }), flush=True)


main()
