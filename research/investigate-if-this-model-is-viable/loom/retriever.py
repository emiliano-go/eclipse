"""Causal span retrieval over a byte stream.

Everything here reads only bytes at or before the query position. That
restriction is the whole point: a match length measured by walking forward from
the query already contains the answer, so a gate keyed on it is circular and
unusable. The signals actually available when predicting stream[p + 1] are the
distance to the earlier occurrence, how far the match extends *backward* from
the query, how many occurrences the cue has, and whether those occurrences
agree on what comes next.

Three mechanisms:

  multi-slot cues. Last-write-wins keeps one occurrence per cue, so a cue that
  recurs locally erases the distant one before it can ever be read. Measured on
  a 115,712-symbol document, a 16-byte anchor marks 10.1% of positions as far
  repeats while the 8-byte cue marks 5.4%: roughly half the distant repetition
  is invisible to a single slot.

  backward gapped growth. The region before the query is extended with a banded
  walk that tolerates a few differences, which separates a repeated phrase from
  an eight-byte collision. Growth stops at the query and never looks past it.

  hops. Cues one or two bytes earlier than the query are tried too, so a phrase
  that is unique at the query but repeated one byte earlier still contributes --
  the match merely has to be that much longer to reach the query, which is
  exactly what the backward walk measures.
"""

import collections

WIDTH = 16          # anchor width; 16-byte cues agreed 0.911 vs 0.822 at 8
SLOTS = 4           # occurrences kept per cue
FAR = 4096          # "far" in the sense the long-context question means
MAX_MISMATCH = 2    # differences tolerated per GAP_WINDOW bytes of growth
GAP_WINDOW = 16
MIN_BACK = 4        # below this a far hit is a collision, not a repeat
MAX_SPANS = 8


class SeedIndex:
    """cue -> up to `slots` most recent positions, oldest first."""

    def __init__(self, width=WIDTH, slots=SLOTS):
        self.width = width
        self.slots = slots
        self.table = {}

    def key_at(self, stream, pos):
        w = self.width
        if pos + 1 < w:
            return None
        return tuple(stream[pos - w + 1:pos + 1])

    def add_at(self, stream, pos):
        key = self.key_at(stream, pos)
        if key is None:
            return
        ring = self.table.get(key)
        if ring is None:
            self.table[key] = [pos]
        else:
            ring.append(pos)
            if len(ring) > self.slots:
                del ring[0]

    def get(self, key):
        return self.table.get(key, ())


def back_extent(stream, p, q, limit, max_mismatch=MAX_MISMATCH, window=GAP_WINDOW):
    """Bytes before p that also match before q, tolerating a few mismatches.

    Compares p-1-n against q-1-n for n >= 0, so every index touched is <= p-1.
    The result is available before the query byte stream[p + 1] is predicted.
    """
    n = 0
    mism = collections.deque()
    while n < limit and p - 1 - n >= 0 and q - 1 - n >= 0:
        if stream[p - 1 - n] != stream[q - 1 - n]:
            mism.append(n)
            while mism and n - mism[0] >= window:
                mism.popleft()
            if len(mism) > max_mismatch:
                break
        n += 1
    return n


def candidates(stream, p, index, far=FAR, hops=2, limit=256, min_back=MIN_BACK):
    """Far occurrences that could predict stream[p + 1], strongest first.

    hop h means the cue ends h bytes before the query, so the matched region has
    to be h+1 bytes longer to reach the query. The proposed byte for a candidate
    is stream[q + h + 1], which lies at or before p whenever far > h + 1.
    """
    out = {}
    for h in range(hops + 1):
        a = p - h
        key = index.key_at(stream, a)
        if key is None:
            continue
        for q in index.get(key):
            if q in out or p - q < far:
                continue
            if q + h + 1 > p:          # refuses anything at or past the query
                continue
            back = back_extent(stream, p, q, limit=min(limit, p, q + 1))
            if back < min_back:
                continue
            out[q] = {
                "q": q,
                "dist": p - q,
                "hop": h,
                "back": back,
                "next": stream[q + h + 1],
            }
    rows = sorted(out.values(), key=lambda r: (-r["back"], r["dist"]))
    return rows[:MAX_SPANS]


def collect(stream, far=FAR, hops=2):
    """Per-position candidates, built causally as the stream is walked."""
    index = SeedIndex()
    recs = []
    for p in range(len(stream) - 1):
        if p + 1 >= index.width:
            cs = candidates(stream, p, index, far=far, hops=hops)
            if cs:
                recs.append({"p": p, "target": stream[p + 1], "cands": cs})
        index.add_at(stream, p)
    return recs
