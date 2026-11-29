"""Does an exact 8-gram cue table carry recall across a context far larger than
any attention window, and does the cost of a lookup grow with that context?

The table maps the eight bytes before a position to the byte at it. Recall is
therefore one lookup per byte: cue the eight bytes ending just before the fact,
read the stored byte, append it, cue again with the eight bytes that now
include it, and the stored continuation threads out one byte at a time. Every
byte recovered is one found by a constant-time lookup at an arbitrary distance,
with no forward pass and no attention.

Two things decide whether that is worth anything, and neither is assumed here.

Depth. A fact 40 MB from where the model is decoding has to be as reachable as
one 40 KB away, or the whole idea collapses into a sliding window with extra
steps. The index is given eight bytes and never the query position, so it
cannot know the depth; the arms below differ only in where the fact sits.

Cue uniqueness. The index sees eight bytes and nothing else, so if the same
eight bytes precede two different facts the most recent one wins and the others
are unreachable. That is a property of the text, not of the index, and it is
measured rather than argued: one arm gives each fact a rare key, the other a
common name that English prose already repeats.

Run:
    "$PY" bench_needle.py --sizes 1 4 16 64 --needles 96
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

W = 8
MASK = (1 << (8 * W)) - 1
WIKI = "/data/ornith-byte/text/simplewiki_20231101.txt"
BANDS = [(0, 64 * 1024), (64 * 1024, 1024 * 1024), (1024 * 1024, 8 * 2**20),
         (8 * 2**20, 1 << 40)]

# Keys whose final eight bytes are rare in English prose, and keys whose final
# eight bytes are not. "Zephyr is " occurs about once in a corpus; "John is "
# occurs thousands of times, so the arms differ only in whether the cue
# identifies the fact it precedes.
RARE = ["Zephyr", "Quillon", "Marchetti", "Vasquez", "Oyelaran", "Halvorsen",
        "Tarkovsky", "Belanger", "Nakashima", "Drogheda", "Ferreira",
        "Lindqvist", "Okonkwo", "Petrossian", "Sandoval", "Wojciech"]
COMMON = ["John", "James", "Mary", "Robert", "David", "William", "Richard",
          "Joseph", "Thomas", "Charles", "Michael", "George", "Edward",
          "Henry", "Peter", "Paul"]


def cue_ints(buf: np.ndarray, w: int = W) -> np.ndarray:
    """Rolling w-byte window as uint64, one per position, oldest byte highest.

    w shifts over the whole array, not w passes over bytes: at 64 MB the
    difference is a few seconds against several minutes.
    """
    n = len(buf) - w + 1
    b = buf.astype(np.uint64)
    v = np.zeros(n, dtype=np.uint64)
    for i in range(w):
        v <<= np.uint64(8)
        v |= b[i:i + n]
    return v


def cue_at(buf: np.ndarray, pos: int) -> int:
    """The uint64 cue of the w bytes ending at ``pos`` (exclusive)."""
    out = 0
    for byte in buf[pos - W:pos]:
        out = ((out << 8) | int(byte)) & MASK
    return out


def build(buf: np.ndarray):
    """Sorted cue table: the byte that followed each cue, and where it sat.

    Sorting on the cue turns a lookup into a binary search. Ties resolve to the
    rightmost occurrence, which is last-write-wins: the most recent occurrence
    of a cue answers and older ones are shadowed.
    """
    keys = cue_ints(buf)
    # There is one cue per position, but the last one has no byte after it, so
    # the value array is one shorter than the cue array. Trimming the cues to
    # the values, rather than the other way round, is what keeps cue k paired
    # with the byte that followed it; letting numpy slice silently would shift
    # every pair by one and make the table look perfect.
    n = len(buf) - W
    keys = keys[:n]
    vals = buf[W:W + n].copy()
    del buf
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    sv = vals[order]
    sp = order.astype(np.int32)
    del keys, vals, order
    return sk, sv, sp


def lookup(sk, sv, sp, cue: int):
    """Rightmost occurrence of ``cue`` as (byte, source position)."""
    i = int(np.searchsorted(sk, np.uint64(cue), side="right")) - 1
    if i < 0 or int(sk[i]) != int(cue):
        return None, None
    return int(sv[i]), int(sp[i])


def thread(sk, sv, sp, cue: int, length: int):
    """Read ``length`` bytes forward by cueing on what was just read."""
    got = []
    src = None
    for _ in range(length):
        byte, p = lookup(sk, sv, sp, cue)
        if byte is None:
            break
        if src is None:
            src = p
        got.append(byte)
        cue = ((cue << 8) | byte) & MASK
    return bytes(got), src



def _mix_np(x):
    """splitmix64 finaliser over a uint64 array, so a 128-bit cue fits a u64."""
    u = np.uint64
    x = x + u(0x9E3779B97F4A7C15)
    x = (x ^ (x >> u(30))) * u(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> u(27))) * u(0x94D049BB133111EB)
    return x ^ (x >> u(31))


def _mix_py(x):
    x &= MASK
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return (x ^ (x >> 31)) & MASK


PRIME = 0x100000001B3


def build16(buf: np.ndarray):
    """Cue table over the sixteen bytes before each position.

    Eight bytes is an arbitrary choice, and at eight bytes a cue that prose
    repeats answers for whichever fact came last. Sixteen bytes was the width
    the key-width probe asked for (median 12, max 15 on repeated names), so this
    is that remedy measured instead of assumed. The 128-bit cue is folded into a
    uint64 by a splitmix finaliser: at 64 MB the expected number of colliding
    pairs among 67 million keys is about 1.2e-4, far below the effect measured.
    """
    a = cue_ints(buf, 8)                       # a[i] = buf[i:i+8]
    n = len(buf) - 16
    hi = a[:n]
    lo = a[8:8 + n]
    keys = _mix_np(hi ^ (lo * np.uint64(PRIME)))
    vals = buf[16:16 + n].copy()
    order = np.argsort(keys, kind="stable")
    return keys[order], vals[order], order.astype(np.int32)


class Table8:
    """Eight-byte cue, uint64 key, rightmost occurrence answers."""
    w = 8
    bytes_per_entry = 13
    def __init__(self, buf):
        self.sk, self.sv, self.sp = build(buf)
    @property
    def n(self):
        return len(self.sk)
    def cue(self, buf, pos):
        return cue_at(buf, pos)
    def bounds(self, cue):
        return (int(np.searchsorted(self.sk, np.uint64(cue), side="left")),
                int(np.searchsorted(self.sk, np.uint64(cue), side="right")))
    def thread(self, cue, length):
        return thread(self.sk, self.sv, self.sp, cue, length)
    def occurrences(self, cue):
        lo, hi = self.bounds(cue)
        return self.sp[lo:hi]


class Table16:
    """Sixteen-byte cue: the remedy the key-width probe asked for."""
    w = 16
    bytes_per_entry = 21
    def __init__(self, buf):
        self.sk, self.sv, self.sp = build16(buf)
    @property
    def n(self):
        return len(self.sk)
    def cue(self, buf, pos):
        hi = int.from_bytes(buf[pos - 16:pos - 8].tobytes(), "big")
        lo = int.from_bytes(buf[pos - 8:pos].tobytes(), "big")
        return (hi, lo)
    def _key(self, cue):
        return _mix_py(cue[0] ^ ((cue[1] * PRIME) & MASK))
    def bounds(self, cue):
        k = np.uint64(self._key(cue))
        return (int(np.searchsorted(self.sk, k, side="left")),
                int(np.searchsorted(self.sk, k, side="right")))
    def thread(self, cue, length):
        hi, lo = cue
        got = []
        src = None
        for _ in range(length):
            k = np.uint64(self._key((hi, lo)))
            i = int(np.searchsorted(self.sk, k, side="right")) - 1
            if i < 0 or int(self.sk[i]) != int(k):
                break
            byte = int(self.sv[i])
            if src is None:
                src = int(self.sp[i])
            got.append(byte)
            hi = ((hi << 8) | (lo >> 56)) & MASK
            lo = ((lo << 8) | byte) & MASK
        return bytes(got), src
    def occurrences(self, cue):
        lo, hi = self.bounds(cue)
        return self.sp[lo:hi]


class TableAdaptive:
    """Eight-byte cue, widened to sixteen only where eight bytes are ambiguous.

    Sixteen-byte cues recovered every planted fact at 64 MB and eight-byte cues
    recovered one in twenty, so width is what failed; but the sixteen-byte table
    costs 21 bytes per position against 13. A cue that occurs once already
    identifies its position, and only a cue that answers with more than one
    distinct byte needs the older eight bytes. So the primary table stays eight
    bytes and the second table holds one row per entry of an ambiguous group,
    for as long as the position has sixteen bytes behind it.
    """
    w = 8
    def __init__(self, buf):
        a = cue_ints(buf, 8)                       # a[i] = buf[i:i+8]
        n = len(buf) - 8
        keys = a[:n].copy()
        vals = buf[8:8 + n].copy()
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        sv = vals[order]
        sp = order.astype(np.int32)
        del keys, vals, order
        # A group is one eight-byte cue. Count the distinct bytes it answers
        # with; more than one means eight bytes cannot choose, which is the
        # only case the older eight bytes can help.
        new_group = np.ones(n, dtype=bool)
        if n > 1:
            new_group[1:] = sk[1:] != sk[:-1]
        gid = np.cumsum(new_group) - 1
        within = np.lexsort((sv, gid))
        g_sorted = gid[within]
        v_sorted = sv[within]
        first_v = np.ones(n, dtype=bool)
        if n > 1:
            first_v[1:] = ((g_sorted[1:] != g_sorted[:-1]) |
                           (v_sorted[1:] != v_sorted[:-1]))
        count = int(gid[-1]) + 1 if n else 0
        distinct = np.bincount(g_sorted[first_v], minlength=count)
        ambiguous = distinct[gid] > 1
        del within, g_sorted, v_sorted, first_v, distinct, new_group, gid
        self.sk, self.sv, self.sp = sk, sv, sp
        take = np.flatnonzero(ambiguous)
        del ambiguous
        # Positions with fewer than sixteen bytes behind them have no second
        # half to record; they are the first few bytes of the haystack and no
        # planted fact sits there.
        keep = take[sp[take] >= 16]
        pos = sp[keep].astype(np.int64)
        hi = a[pos - 8]
        lo = sk[keep]
        exk = _mix_np(hi ^ (lo * np.uint64(PRIME)))
        o = np.argsort(exk, kind="stable")
        self.ek = exk[o]
        self.ep = sp[keep][o]
        self.ev = sv[keep][o]
        self.n_extra = int(len(self.ek))
        self.n_ambiguous = int(len(take))
        del take, keep, pos, hi, lo, exk, o
    @property
    def n(self):
        return len(self.sk)
    @property
    def bytes_per_entry(self):
        n = max(1, self.n)
        return 13.0 + 13.0 * self.n_extra / n
    def cue(self, buf, pos):
        lo = cue_at(buf, pos)
        hi = int.from_bytes(buf[pos - 16:pos - 8].tobytes(), "big") if pos >= 16 else -1
        return (hi, lo)
    def _step(self, hi, lo):
        """One byte for a cue, and the position it came from."""
        p0 = int(np.searchsorted(self.sk, np.uint64(lo), side="left"))
        p1 = int(np.searchsorted(self.sk, np.uint64(lo), side="right"))
        if p1 == p0:
            return None, None
        if p1 - p0 == 1 or hi < 0:
            return int(self.sv[p1 - 1]), int(self.sp[p1 - 1])
        k = np.uint64(_mix_py(hi ^ ((lo * PRIME) & MASK)))
        i = int(np.searchsorted(self.ek, k, side="right")) - 1
        if i < 0 or int(self.ek[i]) != int(k):
            return int(self.sv[p1 - 1]), int(self.sp[p1 - 1])
        return int(self.ev[i]), int(self.ep[i])
    def thread(self, cue, length):
        hi, lo = cue
        got = []
        src = None
        for _ in range(length):
            byte, p = self._step(hi, lo)
            if byte is None:
                break
            if src is None:
                src = p
            got.append(byte)
            hi = ((hi << 8) | (lo >> 56)) & MASK if hi >= 0 else -1
            lo = ((lo << 8) | byte) & MASK
        return bytes(got), src
    def occurrences(self, cue):
        """Every stored position this cue can reach, not just the one read.

        Reading picks one of them; this is the ceiling for any read rule that
        could tell them apart, and it has to follow the same widening, or the
        adaptive arm would be scored against a table it never consults.
        """
        hi, lo = cue
        p0 = int(np.searchsorted(self.sk, np.uint64(lo), side="left"))
        p1 = int(np.searchsorted(self.sk, np.uint64(lo), side="right"))
        if p1 - p0 <= 1 or hi < 0:
            return self.sp[p0:p1]
        k = np.uint64(_mix_py(hi ^ ((lo * PRIME) & MASK)))
        e0 = int(np.searchsorted(self.ek, k, side="left"))
        e1 = int(np.searchsorted(self.ek, k, side="right"))
        return self.ep[e0:e1]
    def extra_frac(self):
        return round(self.n_extra / max(1, self.n), 4)


def _occurrences_sp(sp, bounds_fn, cue):
    lo, hi = bounds_fn(cue)
    return sp[lo:hi]


TABLES = {"8": Table8, "16": Table16, "adaptive": TableAdaptive}


ALPHA = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def make_token(rng, n: int = 8) -> bytes:
    """A token of letters and digits that prose cannot have contained.

    Built from an index array rather than from ``bytes(rng.choice(...))``:
    numpy hands back int64, and ``bytes()`` over an int array writes eight
    little-endian bytes per element, so the token would be mostly NULs and
    every chained lookup after the first would miss for the wrong reason.
    """
    idx = rng.integers(0, len(ALPHA), n)
    return bytes(ALPHA[i] for i in idx)


def random_names(rng, n: int, length: int = 6):
    """Distinct nonsense keys, so no cue collides with corpus text."""
    out = set()
    while len(out) < n:
        out.add("".join(chr(65 + int(d)) for d in rng.integers(0, 26, length)))
    return sorted(out)


def min_unique_context(hb: bytes, at: int, lo: int = 8, hi: int = 64) -> int:
    """Fewest bytes ending at ``at`` that occur exactly once in the haystack.

    This is the key width a fact needs before a lookup can identify it: eight
    bytes is one arbitrary choice, and the number below says what the choice
    costs. Uniqueness is monotone in width, since an extension of a substring
    that occurs once cannot occur twice, so the answer is a binary search and
    not a scan over every width.
    """
    if hb.count(hb[at - hi:at]) > 1:
        return hi + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if hb.count(hb[at - mid:at]) == 1:
            hi = mid
        else:
            lo = mid + 1
    return lo


def plant(hay: bytearray, base: bytes, names, rng):
    """Insert '<name> is <TOKEN>.' at evenly spaced depths.

    Depths are the point: the facts are spread from the last kilobyte to the
    far end of the haystack, so recovery can be read per band rather than as a
    single average that hides a distance effect.
    """
    facts = []
    step = max(1, len(hay) // (len(names) + 1))
    for i, name in enumerate(names):
        for _ in range(64):
            tok = make_token(rng)
            if tok not in base:
                break
        text = (" %s is " % name).encode()
        at = step * (i + 1)
        ins = text + tok + b"."
        hay[at:at + len(ins)] = ins
        facts.append({"name": name, "token": tok,
                      "cue_at": at + len(text),
                      "token_at": at + len(text)})
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 16, 64],
                    help="haystack size in MB")
    ap.add_argument("--needles", type=int, default=96)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--key_bytes", default="8",
                    help="cue width: 8, 16, or adaptive, which keeps eight "
                         "bytes and stores the older eight only where eight "
                         "bytes answer with more than one distinct byte.")
    ap.add_argument("--out", default="/tmp/needle.json")
    a = ap.parse_args()
    key = str(a.key_bytes).lower()
    if key not in TABLES:
        ap.error("--key_bytes must be 8, 16 or adaptive")

    rng = np.random.default_rng(0)
    rows = []
    for mb in a.sizes:
        size = mb * 2**20
        base = Path(WIKI).read_bytes()[a.offset:a.offset + size]

        for arm, pool in (("unique", None), ("rare", RARE), ("common", COMMON)):
            # The rare arm gives every fact its own key. The common arm reuses
            # sixteen names, so four facts share each cue and the table can
            # serve only the most recent of them; that is the failure the arm
            # exists to measure, and suffixing the names to keep them distinct
            # would hide it.
            if pool is None:
                # Keys no corpus can already contain, so a failed lookup can
                # only be a miss and never a shadowing: this arm isolates
                # distance by removing the collision variable entirely.
                names = random_names(rng, a.needles)
            else:
                names = [pool[i % len(pool)] + ("" if i < len(pool) or arm == "common"
                                                else "%d" % i)
                         for i in range(a.needles)]
            hay = bytearray(base)
            facts = plant(hay, base, names, rng)
            haybytes = bytes(hay)
            hayb = np.frombuffer(haybytes, dtype=np.uint8)

            t0 = time.perf_counter()
            tbl = TABLES[key](hayb)
            build_s = time.perf_counter() - t0

            per_band = {b: [0, 0] for b in BANDS}
            ok = first_ok = right_place = miss = reachable = 0
            occs = []
            need = []
            depths = []
            lookup_s = 0.0
            for f in facts:
                cue = tbl.cue(hayb, f["cue_at"])
                # Only the lookups are timed. The key-width probe below scans
                # the whole haystack, and timing it as part of the lookup would
                # report milliseconds where the table spends microseconds.
                t0 = time.perf_counter()
                got, src = tbl.thread(cue, len(f["token"]))
                lookup_s += time.perf_counter() - t0
                # Every occurrence of the cue is already in the table; the only
                # thing that discards them is reading the rightmost one. This
                # counts how often the fact's own occurrence is still present,
                # which is the ceiling for any read rule that can tell
                # occurrences apart.
                locs = tbl.occurrences(cue)
                occs.append(len(locs))
                reachable += bool(np.any(locs == f["token_at"] - tbl.w))
                need.append(min_unique_context(haybytes, f["cue_at"]))
                depth = size - f["token_at"]
                depths.append(depth)
                band = next((b for b in BANDS if b[0] <= depth < b[1]), BANDS[-1])
                per_band[band][1] += 1
                if not got:
                    miss += 1
                    continue
                first_ok += got[:1] == f["token"][:1]
                if got == f["token"]:
                    ok += 1
                    right_place += src == f["token_at"] - tbl.w
                    per_band[band][0] += 1
            n = len(facts)
            row = {
                "mb": mb, "arm": arm, "needles": n,
                "recovered": ok, "recovered_frac": round(ok / n, 4),
                "first_byte_frac": round(first_ok / n, 4),
                "found_exact_occurrence_frac": round(right_place / n, 4),
                "miss_frac": round(miss / n, 4),
                "reachable_frac": round(reachable / n, 4),
                "key_bytes_needed_median": int(np.median(need)) if need else None,
                "key_bytes_needed_max": int(np.max(need)) if need else None,
                "occurrences_median": int(np.median(occs)) if occs else None,
                "depth_kb_median": round(float(np.median(depths)) / 1024, 1),
                "by_depth": {"%d-%d" % b: (round(h / t, 3) if t else None,
                                           t) for b, (h, t) in per_band.items()},
                "index_entries": int(tbl.n),
                "index_mb": round(tbl.n * tbl.bytes_per_entry / 2**20, 1),
                "key_bytes": tbl.w,
                "cue": key,
                "extra_frac": (tbl.extra_frac()
                               if hasattr(tbl, "extra_frac") else None),
                "build_s": round(build_s, 2),
                "us_per_lookup": round(1e6 * lookup_s / max(1, n * tbl.w), 2),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            del tbl, hay

    Path(a.out).write_text(json.dumps(rows, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
