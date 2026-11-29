"""Does looking PAST a mismatch buy coverage?

Exact extension stops at the first differing byte. Real documents repeat a
passage with an edited number, an inserted word or a renamed identifier, so a
strict matcher discards most of the repeat. This measures how much longer a
banded match runs when it is allowed a small number of mismatches, anchored on
an exact 16-byte seed.

Anchored growth is not the same as fuzzy cue matching. A Hamming-1 8-gram cue
fired on 100% of positions at agreement 0.247 and was useless; here the exact
16-byte seed guarantees a true anchor (measured agreement 0.911) and growth is
monotone from it. BLAST has used this asymmetry since 1990.
"""
import sys, json
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.shards import TargetDataset
import torch

W = 16
FAR = 4096
BAND = 16      # window used to judge mismatch density
MAX_MM = 2     # allowed mismatches per BAND bytes


def longest_doc():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        has_bos = any(int(b) == 257 for b in row[1:])
        cur.extend(int(b) for b in row)
        if has_bos:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def extend(s, p, q, gapped):
    n = len(s)
    i = 0
    mm = []
    while p + i < n and q + i < n:
        eq = s[q + i] == s[p + i]
        if not eq:
            if not gapped:
                break
            mm.append(i)
        if gapped:
            recent = sum(1 for x in mm if x > i - BAND)
            if recent > MAX_MM:
                break
        i += 1
    return i


def main():
    s = longest_doc()
    last = {}
    ex, gp = [], []
    for p in range(W - 1, len(s) - 1):
        anchor = tuple(s[p - W + 1:p + 1])
        q = last.get(anchor)
        if q is not None and p - q >= FAR:
            ex.append(extend(s, p, q, False))
            gp.append(extend(s, p, q, True))
        last[anchor] = p
    ex.sort(); gp.sort()
    n = len(ex)
    med = lambda a: a[n // 2]
    sh = lambda a, t: round(sum(1 for x in a if x >= t) / n, 3)
    out = {
        "stage": "gapped",
        "doc": len(s), "anchors_w16": W, "far_hits": n,
        "share_of_stream": round(n / len(s), 4),
        "median_exact": med(ex), "median_gapped": med(gp),
        "p90_exact": ex[int(0.9 * (n - 1))], "p90_gapped": gp[int(0.9 * (n - 1))],
        "ge64_exact": sh(ex, 64), "ge64_gapped": sh(gp, 64),
        "ge128_exact": sh(ex, 128), "ge128_gapped": sh(gp, 128),
        "ge256_exact": sh(ex, 256), "ge256_gapped": sh(gp, 256),
        "coverage_mult_ge64": round(sh(gp, 64) / max(1e-9, sh(ex, 64)), 2),
        "reads": "if gapped coverage is several times exact coverage at 64+ bytes, growth past mismatches is the coverage unlock; if it is 1x, the document has no near-repeats and this direction is dead",
    }
    print(json.dumps(out))


main()
