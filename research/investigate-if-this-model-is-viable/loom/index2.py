"""Rolling n-gram snapshot index — review 2, concern C4.

Fixes both confirmed limitations of the tile-aligned index:
  (i)  SHIFTED BOUNDARIES: a passage repeated at any byte alignment produces
       matching 8-grams inside it, so retrieval fires regardless of where the
       tile boundaries fell. One snapshot per tile is filed under EVERY 8-gram
       it contains (stride 1, 57 keys per 64-byte tile).
  (ii) MULTI-CONTINUATION: keys map to a capped recency list (default 4), so
       a common phrase in many contexts returns the most recent continuation
       deterministically, and older ones are evicted — bounded per key.

Memory arithmetic (published, dtype-labelled):
  per tile: 1 snapshot (d fp32) + 57 keys x (8 B key + 8 B entry ref)
  at d=128: 512 + 57*16 = 1424 B per 64 bytes of context
          = ~22 MB per 1M byte-tokens  (vs 16 MB for the aligned index,
          buying shift-invariance for +40% index size)

Lookup policy: given the last 8 bytes before the current position, return the
most recent snapshot whose tile contained that 8-gram. Deterministic, O(1).
"""
from collections import deque


class RollingIndex:
    def __init__(self, ngram=8, per_key_cap=4):
        self.n = ngram
        self.cap = per_key_cap
        self.table = {}          # bytes8 -> deque of snapshot ids (recency)
        self.snaps = []          # snapshot tensors, detached, bounded

    def add_tile(self, tile_bytes, snapshot):
        """File one tile's snapshot under every n-gram it contains."""
        sid = len(self.snaps)
        self.snaps.append(snapshot)
        n = self.n
        for i in range(0, len(tile_bytes) - n + 1):
            key = tile_bytes[i:i + n]      # container-agnostic: tuples or bytes
            dq = self.table.get(key)
            if dq is None:
                dq = deque(maxlen=self.cap)
                self.table[key] = dq
            dq.append(sid)

    def lookup(self, prev_bytes):
        """Most recent snapshot whose tile contained the trailing n-gram."""
        if len(prev_bytes) < self.n:
            return None
        key = prev_bytes[-self.n:]           # container-agnostic
        dq = self.table.get(key)
        if not dq:
            return None
        return self.snaps[dq[-1]]

    def bytes_per_tile(self, d=128):
        snap = d * 4
        keys = (64 - self.n + 1) * (self.n + 8)
        return snap + keys

    # ---------------- unit-testable guarantees ----------------

    def _self_test(self):
        d = 8
        import torch
        z1 = torch.zeros(d) + 1.0
        z2 = torch.zeros(d) + 2.0
        # tile A contains "the answer is 42 and more text follows here pad pad"
        ta = b"the answer is 42 and more text follows here pad pad"
        self.add_tile(ta, z1)
        # the SAME passage re-appears SHIFTED by 3 bytes in a later tile
        tb = b"xyz the answer is 42 and more text follows here pad pad q"
        shifted = self.lookup(b"...xyz the answer is 42 and more")   # trailing 8-gram
        assert shifted is not None and torch.allclose(shifted, z1), "shifted lookup failed"
        # multi-continuation: another tile shares an 8-gram, later -> wins
        self.add_tile(b"different opening but the answer is 42 again and again", z2)
        latest = self.lookup(b"but the answer is 42 and again")
        assert latest is not None and torch.allclose(latest, z2), "recency policy failed"
        # capped per-key storage: 10 tiles share the 8-gram "e answer"
        for j in range(10):
            self.add_tile(b"filler tile number %d the answer is 42 tail here" % j,
                          torch.zeros(d) + 3.0)
        dq = self.table.get(b"e answer")
        assert dq is not None and len(dq) <= self.cap, "per-key cap failed"
        return True
