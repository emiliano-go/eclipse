"""Masked MQAR — the earn-or-leave battery for the LOOM delta-rule levels.

WHAT THIS MEASURES
------------------
Trained LOOM checkpoints are scored ONLY on the bytes of the value that a query
asks for.  Everything else in the stream is masked out of the loss.  If the
model can carry a key -> value binding (and re-bind it) across 64..1024 bytes,
the CE at those masked positions drops below the unbound-query floor; if the
binding is not in any state, the bytes are unguessable and the CE sits at that
floor.

Two arms, exactly as pre-registered (`.totem` memory 9da943b4):

  Arm A "overwrite"   the same key is bound to value v1, then re-bound to v2
                      later in the stream; queries after the re-binding must
                      return v2.  This is the job an index that keeps the FIRST
                      occurrence structurally cannot do.
  Arm B "degraded"    the query cue is the binding key with 1-2 bytes changed,
                      placed so that EVERY 8-gram of the cue is destroyed (see
                      `corruption_sites`).  No 64-byte tile matches and no
                      8-gram index entry matches; only a state that generalises
                      over a near-copy of the key can answer.

Falsifiers (pre-registered): the levels must beat window-only AND window+index
on Arm B at 128-512 bytes, and beat a no-forget additive linear state on Arm A.
Both are adjudicated here with a paired test over identical streams.
"Beats" is deliberately strict: the paired 95% CI of the CE difference must lie
below -margin-ce AND the accuracy difference must exceed +margin-acc, so a CE
wiggle without an accuracy gain does not earn the levels their place.

STREAM LAYOUT
-------------
    [lead filler]
    [MARK key value] * n_bind          bindings, shuffled
    [>= distance bytes of filler]      the controlled gap
    [MARK cue value] * n_pairs         queries, shuffled; value bytes are scored
    [trail filler]

`distance` is a controlled FLOOR and is met exactly: the gap between the
binding block and the query block equals `distance`, and the measured cue ->
answer distance (>= distance, larger for later queries in the block) is recorded
per query and reported per cell.  The randomised 0..jitter-1 offset goes on the
LEAD only, so every record's position modulo the 64-byte tile size is random —
no single tile alignment can decide a result — while the distances stay exact.

MARK is a real vocabulary id (default 257, the document boundary that occurs
once per 1024-byte shard).  Payload bytes are drawn from [byte_lo, byte_hi),
default [9, 250) — the alphabet actually present in the shards (ids 250-255, 258
and 259 never occur, so their embeddings are untrained and would inject a large
random vector).

CONTROLS (never adjudicated)
----------------------------
  adjacent  each query is preceded IMMEDIATELY by its own binding, so the value
            is inside the 128-byte window.  This is the readout gate: if an arm
            cannot copy an adjacent 16-byte random value, that arm's failure on
            the real arms says nothing about its state, only that its readout
            path cannot express recall at all.
  nopair    no bindings at all; cues and values are fresh.  This is the
            empirical "unguessable byte" floor for that arm, so CE can be read
            as a distance above chance instead of against ln(260).

CAVEAT THAT THE OUTPUT REPEATS
------------------------------
The shipped checkpoints (loom4_*.pt, loom2_*.pt) were trained on next-byte text
CE with planted verbatim repeats.  They were never trained on key -> value
association, so a near-chance result on Arm A/B is the PREDICTED outcome for
every arm and is not by itself evidence about delta-rule capacity.  The battery
is decisive for checkpoints trained with this curriculum (or fine-tuned on it);
on the shipped ones it is a re-purposability test, and the `adjacent` control is
the gate that says whether it is informative at all.

ARMS
----
Only five loom4 checkpoints exist (base/bank/idxr/bank_idxr/full); no loom4
levels-only or levels+index model was ever trained, so the two arms that carry
the levels come from the v2 grid (tile-aligned dict index) and are loaded into
`Loom2` rather than `Loom4`.  Loading a v2 checkpoint into Loom4 would silently
swap its index for the rolling one and evaluate a model that was never trained.
Every arm records its `arch` and `note`; `full` is flagged `extra` because it
confounds levels with bank + MoE + z_p.

    python loom/mqar.py --self-test
    python loom/mqar.py --quick
    python loom/mqar.py --arms base,idxr,levels,levels_index,noforget --trials 8

Output: one JSON line per cell on stderr-free stdout, human tables, a verdict,
and a machine-readable dump at --out (default /data/ornith-byte/mqar_results.json).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("/home/eclipse/Documents/GitHub/eclipse/src", _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from byte_agent.shards import TargetDataset  # noqa: E402
from v2 import Loom2  # noqa: E402
from v4 import Loom4  # noqa: E402

VOCAB = 260
SPACE_ID = 256          # the shards' space token (24% of all bytes)
MARKER_ID = 257         # document boundary: in-vocabulary, seen ~once per shard
PAYLOAD_LO, PAYLOAD_HI = 9, 250   # half-open range actually present in the data
NGRAM = 8               # RollingIndex n-gram length (loom/index2.py)
KINDS = ("overwrite", "degraded", "nopair", "adjacent")
DATA_KINDS = ("overwrite", "degraded")

CAVEATS = [
    "The shipped checkpoints were trained on next-byte text CE with planted verbatim repeats, "
    "not on key->value association. A near-chance Arm A/B result is the predicted outcome for "
    "every arm and is NOT evidence about delta-rule capacity; it measures re-purposability only.",
    "The 'levels' and 'levels_index' arms come from the v2 grid: no loom4 levels-only checkpoint "
    "exists. They are loaded into Loom2 because a v2 model's index is the tile-aligned dict, not "
    "the rolling index; loading it into Loom4 would evaluate a different model than was trained.",
    "The 'full' arm confounds the levels with the summary bank, MoE and z_p; it is reported as "
    "extra, never as the preregistered 'window+levels+index' arm.",
    "Both shipped indexes return the NEWEST snapshot for a repeated key (dict overwrite in v2, "
    "deque[-1] in the rolling index), so Arm A does not by itself separate the delta rule from an "
    "exact index. --index-policy oldest evaluates the 'index that cannot overwrite' variant.",
    "Window geometry: at distance=64 the 128-byte window still sees the pair, so 64 is a control "
    "row, not a recall row. 128 is the first distance at which the pair is outside the window at "
    "the first scored byte.",
]


# --------------------------------------------------------------------------- #
# data structures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Query:
    """One query record: what was written, what is expected, and how far away."""

    cue: Tuple[int, ...]
    key: Tuple[int, ...]
    value: Tuple[int, ...]
    marker_pos: int
    cue_pos: int
    value_pos: int
    dist: Optional[int]              # cue_pos - end of the answering value; None = unbound
    bind_index: Optional[int]        # index into the binding list that answers
    corrupt: Tuple[Tuple[int, int], ...] = ()   # (position in cue, replacement byte)


@dataclass
class Stream:
    """A generated MQAR stream plus the exact positions that may be scored."""

    ids: torch.Tensor                 # (1, T) long, CPU
    score_pos: torch.Tensor           # (S,) long, absolute positions of scored bytes
    targets: torch.Tensor             # (S,) long, the byte that must be predicted
    queries: List[Query]
    cell: Tuple[str, int, int]        # (kind, distance label, n_pairs)
    trial: int
    meta: dict = field(default_factory=dict)

    @property
    def n_bytes(self) -> int:
        return int(self.score_pos.numel())

    @property
    def n_queries(self) -> int:
        return len(self.queries)

    @property
    def length(self) -> int:
        return int(self.ids.shape[1])


@dataclass(frozen=True)
class ArmSpec:
    """Where a checkpoint lives, which class rebuilds it, and why it is here."""

    name: str
    file: str
    arch: str          # "v2" -> Loom2, "v4" -> Loom4
    role: str          # "prereg" | "baseline" | "extra"
    note: str


ARM_TABLE: Dict[str, ArmSpec] = {
    "base": ArmSpec("base", "loom4_base.pt", "v4", "prereg",
                    "window only: 128-byte window + 4 sink slots"),
    "bank": ArmSpec("bank", "loom4_bank.pt", "v4", "prereg",
                    "window + summary bank (exact layers every 4th block)"),
    "idxr": ArmSpec("idxr", "loom4_idxr.pt", "v4", "prereg",
                    "window + shift-invariant rolling 8-gram index"),
    "levels": ArmSpec("levels", "loom2_mem4g.pt", "v2", "prereg",
                      "window + 4 delta-rule levels with GDN-2 gates; v2 checkpoint, no loom4 "
                      "levels-only model was trained"),
    "levels_index": ArmSpec("levels_index", "loom2_m4gi.pt", "v2", "prereg",
                            "window + 4 levels + tile-aligned dict index; v2 checkpoint, so its "
                            "index is NOT the rolling index"),
    "noforget": ArmSpec("noforget", "loom2_mem4.pt", "v2", "baseline",
                        "window + 4 levels with gdn2=False: the additive no-forget linear state "
                        "that the Arm A falsifier is written against"),
    "full": ArmSpec("full", "loom4_full.pt", "v4", "extra",
                    "levels + rolling index + summary bank + MoE + z_p; confounded, reported as extra"),
    "bank_idxr": ArmSpec("bank_idxr", "loom4_bank_idxr.pt", "v4", "extra",
                         "window + summary bank + rolling index (both retrieval organs, no levels)"),
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _rng(*parts) -> random.Random:
    """Deterministic RNG keyed by arbitrary parts (str seeding is hash-seed safe)."""
    return random.Random("|".join(str(p) for p in parts))


def _unique_seq(rng: random.Random, n: int, lo: int, hi: int,
                taken: set) -> Tuple[int, ...]:
    """Draw an n-byte tuple from [lo, hi) that is not in `taken`."""
    if hi - lo < 2:
        raise ValueError("payload alphabet must hold at least 2 symbols")
    for _ in range(10_000):
        seq = tuple(rng.randrange(lo, hi) for _ in range(n))
        if seq not in taken:
            taken.add(seq)
            return seq
    raise RuntimeError(f"could not draw a unique {n}-byte payload from [{lo},{hi})")


def _draw_payload(rng: random.Random, n: int, lo: int, hi: int, taken: set,
                  mode: str, filler: "Filler") -> Tuple[int, ...]:
    """Draw an n-byte key/value payload.

    mode="random" is the pre-registered task: fresh bytes from the observed
    alphabet, so the value is unguessable and only recall can lower the CE.
    mode="text" copies a window of the held-out text instead.  That is a
    DIAGNOSTIC, not the task: it asks whether the failure is "no copy/recall
    circuit" or "random bytes are out of distribution".  A text payload can
    occur elsewhere in the filler, so its CE is a lower bound, not a result.
    """
    if mode == "random":
        return _unique_seq(rng, n, lo, hi, taken)
    if mode != "text":
        raise ValueError(f"unknown payload mode {mode!r}")
    span = len(filler.buf) - n - 1
    for _ in range(2_000):
        start = rng.randrange(0, span)
        seq = tuple(filler.buf[start:start + n].tolist())
        if seq not in taken:
            taken.add(seq)
            return seq
    raise RuntimeError("could not draw a unique text payload; lower --key-len/--val-len")


def corruption_sites(key_len: int, mode: str = "spread", ngram: int = NGRAM) -> Tuple[int, ...]:
    """Positions to corrupt so that every n-gram of the cue is destroyed.

    An n-gram starting at s covers bytes [s, s+n-1]; a corrupted byte at p kills
    every gram with s in [p-n+1, p].  Greedy on the first uncovered start gives
    the minimum count: key_len 8-16 needs 1-2 sites, which is exactly the
    pre-registered "1-2 bytes changed" budget.

    mode="contiguous" places the same count of bytes adjacently in the middle
    instead; that leaves clean n-grams on purpose (an ablation showing that the
    rolling index still fires when the corruption is not spread).
    """
    if not ngram <= key_len:
        raise ValueError(f"key_len={key_len} is shorter than the {ngram}-gram index")
    if mode == "contiguous":
        # 1-2 bytes at the START of the cue: a realistic single failure burst,
        # and deliberately an ablation — for a 16-byte key the trailing 8-grams
        # stay clean, so the rolling index still fires on them.
        n = 1 if key_len <= 12 else 2
        return tuple(range(n))
    sites: List[int] = []
    s = 0
    last_start = key_len - ngram
    while s <= last_start:
        p = min(s + ngram - 1, key_len - 1)
        sites.append(p)
        s = p + 1
    return tuple(sites)


def clean_ngrams(key_len: int, sites: Sequence[int], ngram: int = NGRAM) -> int:
    """How many of the cue's n-grams survive (contain no corrupted byte)."""
    return sum(
        1
        for s in range(0, key_len - ngram + 1)
        if not any(s <= p <= s + ngram - 1 for p in sites)
    )


def _replacement(rng: random.Random, original: int, lo: int, hi: int) -> int:
    span = hi - lo
    if span < 2:
        raise ValueError("payload alphabet must hold at least 2 symbols")
    return lo + (original - lo + 1 + rng.randrange(span - 1)) % span


# --------------------------------------------------------------------------- #
# filler text
# --------------------------------------------------------------------------- #
class Filler:
    """A contiguous slice of held-out text used for every non-record byte."""

    def __init__(self, buf: torch.Tensor, split: str = "val"):
        if buf.ndim != 1 or buf.numel() < 1024:
            raise ValueError("filler must be a 1-D tensor with at least 1024 bytes")
        self.buf = buf.long().cpu()
        self.split = split

    @classmethod
    def from_shards(cls, path: str, n_bytes: int) -> "Filler":
        ds = TargetDataset(path, seq_len=1024)
        chunks, total = [], 0
        for i in range(len(ds)):
            s = torch.as_tensor(ds[i][0]).long()
            chunks.append(s)
            total += int(s.numel())
            if total >= n_bytes:
                break
        if total < n_bytes:
            raise RuntimeError(f"{path} holds {total} bytes, need {n_bytes}")
        return cls(torch.cat(chunks)[:n_bytes], split=os.path.basename(path))

    @classmethod
    def synthetic(cls, n_bytes: int, seed: int = 0) -> "Filler":
        g = torch.Generator().manual_seed(seed)
        return cls(torch.randint(PAYLOAD_LO, PAYLOAD_HI, (n_bytes,), generator=g), split="synthetic")

    def take(self, start: int, n: int) -> torch.Tensor:
        return self.buf[start:start + n]


# --------------------------------------------------------------------------- #
# stream generation
# --------------------------------------------------------------------------- #
def build_stream(kind: str, distance: int, n_pairs: int, *, trial: int,
                 filler: Filler, marker: int = MARKER_ID,
                 key_len: int = 16, val_len: int = 16,
                 byte_lo: int = PAYLOAD_LO, byte_hi: int = PAYLOAD_HI,
                 cue_mode: str = "spread", jitter: int = 64,
                 payload_mode: str = "random") -> Stream:
    """Generate one masked-MQAR stream.

    `distance` is a floor on cue_pos - end_of_answering_value, not the exact
    distance; the exact per-query distance is measured and stored.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1")
    rng = _rng("mqar", kind, distance, n_pairs, trial)
    K, V = key_len, val_len
    rec = 1 + K + V
    lead = 32 + (rng.randrange(0, jitter) if jitter > 0 else 0)

    if kind == "adjacent":
        # interleaved: binding record immediately followed by its query record
        total = lead + n_pairs * 2 * rec + 16
        bind_base = lead
        query_base = -1
    else:
        n_bind = 2 * n_pairs if kind == "overwrite" else (0 if kind == "nopair" else n_pairs)
        gap = distance                     # exact floor: jitter lives on the lead only
        bind_base = lead
        query_base = lead + n_bind * rec + gap
        total = query_base + n_pairs * rec + 16
    if total > len(filler.buf):
        raise ValueError(
            f"stream of {total} bytes exceeds the {len(filler.buf)}-byte filler; "
            f"raise --filler-bytes (needed for distance={distance}, pairs={n_pairs}, "
            f"kind={kind})")

    start = rng.randrange(0, len(filler.buf) - total + 1)
    buf = filler.take(start, total).tolist()
    spans: List[Tuple[int, int, str]] = []

    def write(pos: int, seq: Sequence[int], label: str) -> None:
        if pos < 0 or pos + len(seq) > total:
            raise AssertionError(f"record {label} at {pos}+{len(seq)} exceeds stream {total}")
        buf[pos:pos + len(seq)] = list(seq)
        spans.append((pos, pos + len(seq), label))

    # ---- payloads: unique keys and unique values inside one stream ----------
    taken_keys: set = set()
    keys = [_draw_payload(rng, K, byte_lo, byte_hi, taken_keys, payload_mode, filler)
            for _ in range(n_pairs)]
    taken_vals: set = set()
    n_vals = 2 * n_pairs if kind == "overwrite" else n_pairs
    if kind == "nopair":
        n_vals = n_pairs                     # fresh query values only
    vals = [_draw_payload(rng, V, byte_lo, byte_hi, taken_vals, payload_mode, filler)
            for _ in range(max(1, n_vals))]

    # ---- bindings -----------------------------------------------------------
    bind_pos: Dict[Tuple[int, int], Tuple[int, int]] = {}
    if kind in ("overwrite", "degraded"):
        if kind == "overwrite":
            # TWO WAVES: every first binding precedes every re-binding, so the
            # re-binding really is "mid-stream" and the answering snapshot is
            # always the later one. Shuffling across both waves would let a
            # re-binding land before its own first binding.
            first = list(range(n_pairs))
            second = list(range(n_pairs))
            rng.shuffle(first)
            rng.shuffle(second)
            order = [(i, 0) for i in first] + [(i, 1) for i in second]
        else:
            order = [(i, 0) for i in range(n_pairs)]
            rng.shuffle(order)
        for j, (i, slot) in enumerate(order):
            pos = bind_base + j * rec
            value = vals[i * 2 + slot] if kind == "overwrite" else vals[i]
            write(pos, (marker,), f"bindmark{j}")
            write(pos + 1, keys[i], f"bindkey{j}")
            write(pos + 1 + K, value, f"bindval{j}")
            bind_pos[(i, slot)] = (pos + 1, pos + 1 + K)

    # ---- queries ------------------------------------------------------------
    if kind == "adjacent":
        recs: List[Tuple[int, int]] = []     # (binding record start, query record start)
        for j in range(n_pairs):
            b0 = lead + (2 * j) * rec
            q0 = b0 + rec
            write(b0, (marker,), f"adjmark{j}")
            write(b0 + 1, keys[j], f"adjkey{j}")
            write(b0 + 1 + K, vals[j], f"adjval{j}")
            recs.append((b0, q0))
        bind_pos = {(j, 0): (recs[j][0] + 1, recs[j][0] + 1 + K) for j in range(n_pairs)}

    qorder = list(range(n_pairs))
    rng.shuffle(qorder)
    score_pos: List[int] = []
    targets: List[int] = []
    queries: List[Query] = []
    for j, i in enumerate(qorder):
        qpos = lead + (2 * i + 1) * rec if kind == "adjacent" else query_base + j * rec
        if kind == "degraded":
            sites = corruption_sites(K, cue_mode)
            corrupt = tuple((p, _replacement(rng, keys[i][p], byte_lo, byte_hi)) for p in sites)
            cue = list(keys[i])
            for p, b in corrupt:
                cue[p] = b
            cue_t = tuple(cue)
            answer = vals[i]
            bind_index, slot = i, 0
        elif kind == "overwrite":
            cue_t = keys[i]
            answer = vals[i * 2 + 1]              # the re-binding wins
            corrupt = ()
            bind_index, slot = i, 1
        elif kind == "nopair":
            cue_t = keys[i]
            answer = vals[i]
            corrupt = ()
            bind_index, slot = None, 0
        else:                                     # adjacent
            cue_t = keys[i]
            answer = vals[i]
            corrupt = ()
            bind_index, slot = i, 0
        write(qpos, (marker,), f"qmark{j}")
        write(qpos + 1, cue_t, f"qcue{j}")
        write(qpos + 1 + K, answer, f"qval{j}")
        cue_pos = qpos + 1
        value_pos = qpos + 1 + K
        if bind_index is None:
            dist = None
        else:
            _, bind_value_pos = bind_pos[(bind_index, slot)]
            dist = cue_pos - (bind_value_pos + V)
        score_pos.extend(value_pos + u for u in range(V))
        targets.extend(answer)
        queries.append(Query(cue=cue_t, key=keys[i], value=answer, marker_pos=qpos,
                             cue_pos=cue_pos, value_pos=value_pos, dist=dist,
                             bind_index=bind_index, corrupt=corrupt))

    # ---- structural invariants (cheap, always on) --------------------------
    if len(set(score_pos)) != len(score_pos):
        raise AssertionError("scored positions overlap")
    spans.sort()
    for (a0, a1, la), (b0, b1, lb) in zip(spans, spans[1:]):
        if a1 > b0:
            raise AssertionError(f"records {la} and {lb} overlap")
    if len(keys) != len(set(keys)):
        raise AssertionError("keys are not unique inside the stream")

    dists = [q.dist for q in queries if q.dist is not None]
    meta = {
        "kind": kind,
        "distance_label": distance,
        "n_pairs": n_pairs,
        "trial": trial,
        "key_len": K,
        "val_len": V,
        "marker": marker,
        "payload": [byte_lo, byte_hi],
        "payload_mode": payload_mode,
        "cue_mode": cue_mode if kind == "degraded" else None,
        "n_bindings": len(bind_pos),
        "stream_len": total,
        "min_dist": min(dists) if dists else None,
        "mean_dist": round(statistics.fmean(dists), 2) if dists else None,
        "max_dist": max(dists) if dists else None,
        "clean_ngrams": (clean_ngrams(K, [p for p, _ in queries[0].corrupt])
                         if kind == "degraded" else None),
        "filler_start": start,
        "filler_split": filler.split,
        "spans": spans,
    }
    if kind == "degraded":
        for q in queries:
            if clean_ngrams(K, [p for p, _ in q.corrupt]) != meta["clean_ngrams"]:
                raise AssertionError("corruption sites differ between queries")
    return Stream(ids=torch.tensor(buf, dtype=torch.long)[None],
                  score_pos=torch.tensor(score_pos, dtype=torch.long),
                  targets=torch.tensor(targets, dtype=torch.long),
                  queries=queries, cell=(kind, distance, n_pairs), trial=trial, meta=meta)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_logits(logits: torch.Tensor, stream: Stream) -> dict:
    """CE / accuracy on the masked query bytes only.

    `logits` is (1, T, VOCAB). Position p is predicted by logits[:, p-1]; only
    positions in `stream.score_pos` enter the loss, so every non-query byte is
    masked out exactly as the pre-registration requires.
    """
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError(f"expected logits (1,T,V), got {tuple(logits.shape)}")
    if logits.shape[1] != stream.length:
        raise ValueError(f"logits length {logits.shape[1]} != stream length {stream.length}")
    dev = logits.device
    pos = stream.score_pos.to(dev)
    if pos.numel() == 0:
        raise ValueError("stream has no scored positions")
    if int(pos.min()) < 1:
        raise ValueError("a scored position is 0; it has no preceding prediction")
    V = int(stream.meta["val_len"])
    if pos.numel() % V != 0:
        raise AssertionError("scored positions are not a whole number of value blocks")
    pred = logits[0].index_select(0, pos - 1).float()
    tgt = stream.targets.to(dev)
    ce = float(F.cross_entropy(pred, tgt))
    top = pred.argmax(dim=-1)
    hit = top == tgt
    ok = hit.view(-1, V).all(dim=1)
    return {
        "ce": ce,
        "acc": float(hit.float().mean()),
        "acc_first": float(hit[0::V].float().mean()),
        "exact": float(ok.float().mean()),
        "n_bytes": int(pos.numel()),
        "n_queries": int(ok.numel()),
    }


def score_stream(model: torch.nn.Module, stream: Stream, device: str) -> dict:
    """Run the model on one stream and score the masked query bytes."""
    ids = stream.ids.to(device)
    t0 = time.time()
    with torch.no_grad():
        logits = model(ids, ids_cpu=stream.ids)
    if device != "cpu":
        torch.cuda.synchronize()
    out = score_logits(logits, stream)
    out["ms"] = round((time.time() - t0) * 1000.0, 1)
    return out


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def _oldest_index_class():
    """RollingIndex whose lookup returns the OLDEST retained snapshot."""
    from index2 import RollingIndex

    class OldestRollingIndex(RollingIndex):
        def lookup(self, prev_bytes):
            if len(prev_bytes) < self.n:
                return None
            dq = self.table.get(prev_bytes[-self.n:])
            if not dq:
                return None
            return self.snaps[dq[0]]

    return OldestRollingIndex


@contextlib.contextmanager
def index_policy(policy: str):
    """Patch the rolling index's recency policy for the duration of a forward."""
    if policy == "newest":
        yield
        return
    if policy != "oldest":
        raise ValueError(f"unknown index policy {policy!r}")
    import v4 as v4mod

    previous = v4mod.RollingIndex
    v4mod.RollingIndex = _oldest_index_class()
    try:
        yield
    finally:
        v4mod.RollingIndex = previous


def load_checkpoint(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "model" not in blob:
        raise RuntimeError(f"{path} is not a LOOM checkpoint (no 'model' key)")
    return blob


def build_model(blob: dict, arch: str) -> torch.nn.Module:
    """Rebuild the exact class the checkpoint was trained as."""
    sd = blob["model"]
    d = int(sd["emb.weight"].shape[1])
    if sd["emb.weight"].shape[0] != VOCAB:
        raise RuntimeError(f"unexpected vocabulary {sd['emb.weight'].shape[0]} != {VOCAB}")
    layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    kw = dict(blob.get("kw") or {})
    kw.pop("d", None)
    kw.pop("layers", None)
    cls = Loom2 if arch == "v2" else Loom4
    model = cls(d=d, layers=layers, **kw)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_arm(spec: ArmSpec, ckpt_dir: str, device: str) -> Tuple[torch.nn.Module, dict]:
    blob = load_checkpoint(os.path.join(ckpt_dir, spec.file))
    model = build_model(blob, spec.arch).to(device).eval()
    info = {
        "arm": spec.name,
        "file": spec.file,
        "arch": spec.arch,
        "role": spec.role,
        "note": spec.note,
        "kw": blob.get("kw"),
        "params": sum(p.numel() for p in model.parameters()),
        "trained_as": blob.get("arm") or blob.get("config"),
    }
    return model, info


# --------------------------------------------------------------------------- #
# cells and evaluation
# --------------------------------------------------------------------------- #
def make_cells(kinds: Sequence[str], distances: Sequence[int], pairs: Sequence[int],
               trials: int, controls: Sequence[str]) -> List[Tuple[str, int, int, int]]:
    """One (kind, distance, n_pairs, trials) tuple per grid cell. Controls use half."""
    cells: List[Tuple[str, int, int, int]] = []
    for kind in kinds:
        for d in distances:
            for p in pairs:
                cells.append((kind, d, p, trials))
    ctrials = max(1, trials // 2)
    if "nopair" in controls:
        for d in distances:
            for p in pairs:
                cells.append(("nopair", d, p, ctrials))
    if "adjacent" in controls:
        for p in pairs:
            cells.append(("adjacent", 0, p, ctrials))
    return cells


def build_streams(cells, filler: Filler, cfg: dict) -> Dict[Tuple[str, int, int], List[Stream]]:
    out: Dict[Tuple[str, int, int], List[Stream]] = {}
    for kind, distance, n_pairs, trials in cells:
        key = (kind, distance, n_pairs)
        if key in out:
            raise AssertionError(f"duplicate cell {key}")
        out[key] = [
            build_stream(kind, distance, n_pairs, trial=t, filler=filler,
                         marker=cfg["marker"], key_len=cfg["key_len"], val_len=cfg["val_len"],
                         byte_lo=cfg["byte_lo"], byte_hi=cfg["byte_hi"],
                         cue_mode=cfg["cue_mode"], jitter=cfg["jitter"],
                         payload_mode=cfg["payload_mode"])
            for t in range(trials)
        ]
    return out


def _series(per_arm: dict, arm: str, kind: str,
            distances: Optional[Sequence[int]] = None,
            pairs: Optional[Sequence[int]] = None) -> List[dict]:
    """Per-trial metrics for one arm/kind, in a canonical order shared by all arms."""
    rows: List[dict] = []
    for (k, d, p), trials in sorted(per_arm[arm].items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if k != kind:
            continue
        if distances is not None and d not in distances:
            continue
        if pairs is not None and p not in pairs:
            continue
        rows.extend(trials)
    return rows


def paired_delta(per_arm: dict, arm_a: str, arm_b: str, kind: str,
                 distances: Optional[Sequence[int]] = None,
                 pairs: Optional[Sequence[int]] = None) -> dict:
    """Paired CE/accuracy difference on IDENTICAL streams, with a 95% CI.

    Every arm is evaluated on the same generated streams, so the per-trial
    difference is the right statistic: it removes stream-to-stream variance.
    """
    A = _series(per_arm, arm_a, kind, distances, pairs)
    B = _series(per_arm, arm_b, kind, distances, pairs)
    if not A or len(A) != len(B):
        raise AssertionError(f"unpaired series {arm_a}({len(A)}) vs {arm_b}({len(B)})")
    dce = [x["ce"] - y["ce"] for x, y in zip(A, B)]
    dacc = [x["acc"] - y["acc"] for x, y in zip(A, B)]
    n = len(dce)
    mean = statistics.fmean(dce)
    if n > 1:
        se = statistics.stdev(dce) / math.sqrt(n)
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
    else:
        se = float("inf")
        ci_lo, ci_hi = float("-inf"), float("inf")
    return {
        "arms": [arm_a, arm_b],
        "kind": kind,
        "distances": list(distances) if distances is not None else "all",
        "n_pairs_observations": n,
        "ce_a": round(statistics.fmean(x["ce"] for x in A), 4),
        "ce_b": round(statistics.fmean(y["ce"] for y in B), 4),
        "dce": round(mean, 5),
        "dce_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "dce_win_rate": round(sum(d < 0 for d in dce) / n, 3),
        "dacc": round(statistics.fmean(dacc), 5),
        "dacc_win_rate": round(sum(d > 0 for d in dacc) / n, 3),
    }


def adjudicate(per_arm: dict, arms: Sequence[str], levels_arm: str, noforget_arm: str,
               band: Sequence[int] = (128, 256, 512), margin_ce: float = 0.05,
               margin_acc: float = 0.01) -> dict:
    """Apply the two pre-registered falsifiers and the readout validity gate."""
    present = set(arms)
    needed = {levels_arm, noforget_arm, "base", "idxr"}
    missing = sorted(needed - present)
    result: dict = {"levels_arm": levels_arm, "noforget_arm": noforget_arm,
                    "band": list(band), "margin_ce": margin_ce, "margin_acc": margin_acc,
                    "conditions": {}, "validity": {}, "verdict": None, "missing_arms": missing}
    if missing:
        result["verdict"] = "SKIPPED"
        result["reason"] = f"missing arms: {', '.join(missing)}"
        return result
    if not band:
        result["verdict"] = "SKIPPED"
        result["reason"] = "none of the preregistered falsifier distances 128/256/512 were run"
        return result

    # ---- readout gate: can the levels arm copy an ADJACENT value at all? ----
    adj = _series(per_arm, levels_arm, "adjacent")
    nop = _series(per_arm, levels_arm, "nopair")
    if not adj or not nop:
        result["validity"]["readout_gate"] = {"available": False}
        result["verdict"] = "INCONCLUSIVE_CONTROLS"
        result["reason"] = ("the readout gate needs both controls; run with "
                            "--controls adjacent,nopair")
        return result
    gate = {"adjacent_ce": round(statistics.fmean(x["ce"] for x in adj), 4),
            "nopair_ce": round(statistics.fmean(x["ce"] for x in nop), 4),
            "adjacent_acc": round(statistics.fmean(x["acc"] for x in adj), 4)}
    gate["lift_ce"] = round(gate["nopair_ce"] - gate["adjacent_ce"], 4)
    gate["passed"] = bool(gate["lift_ce"] > 0.5)
    result["validity"]["readout_gate"] = gate

    # ---- falsifier B: levels vs window-only and vs window+index on Arm B ----
    for other in ("base", "idxr"):
        stat = paired_delta(per_arm, levels_arm, other, "degraded", distances=band)
        stat["passed"] = bool(stat["dce_ci95"][1] < -margin_ce and stat["dacc"] > margin_acc)
        result["conditions"][f"B_levels_vs_{other}"] = stat

    # ---- falsifier A: levels vs the no-forget additive linear state --------
    stat = paired_delta(per_arm, levels_arm, noforget_arm, "overwrite")
    stat["passed"] = bool(stat["dce_ci95"][1] < -margin_ce)
    result["conditions"][f"A_levels_vs_{noforget_arm}"] = stat

    # secondary: the levels+index arm, reported but never decisive
    if "levels_index" in present:
        for other in ("base", "idxr"):
            s2 = paired_delta(per_arm, "levels_index", other, "degraded", distances=band)
            s2["passed"] = bool(s2["dce_ci95"][1] < -margin_ce and s2["dacc"] > margin_acc)
            result["conditions"][f"B_levels_index_vs_{other}"] = s2

    b_ok = all(result["conditions"][f"B_levels_vs_{o}"]["passed"] for o in ("base", "idxr"))
    a_ok = result["conditions"][f"A_levels_vs_{noforget_arm}"]["passed"]
    if not gate["passed"]:
        result["verdict"] = "INCONCLUSIVE_READOUT"
        result["reason"] = ("the levels arm cannot copy a value that sits in its own window, so its "
                            "Arm A/B result measures the readout path, not the state")
    elif a_ok and b_ok:
        result["verdict"] = "KEEP"
        result["reason"] = "levels beat window-only and window+index on Arm B, and the no-forget state on Arm A"
    else:
        result["verdict"] = "REMOVE"
        result["reason"] = "falsifier fired: " + ", ".join(
            [f"B_vs_{o}" for o in ("base", "idxr") if not result["conditions"][f"B_levels_vs_{o}"]["passed"]]
            + ([f"A_vs_{noforget_arm}"] if not a_ok else []))
    result["caveats"] = CAVEATS
    return result


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _cell(per_arm: dict, arm: str, kind: str, distance: int, n_pairs: int) -> Optional[dict]:
    trials = per_arm[arm].get((kind, distance, n_pairs))
    if not trials:
        return None
    return {
        "ce": statistics.fmean(t["ce"] for t in trials),
        "acc": statistics.fmean(t["acc"] for t in trials),
        "exact": statistics.fmean(t["exact"] for t in trials),
        "n": len(trials),
        "ce_trials": [round(t["ce"], 5) for t in trials],
        "acc_trials": [round(t["acc"], 5) for t in trials],
    }


def aggregate(per_arm: dict, arms: Sequence[str], cells) -> dict:
    out: dict = {}
    for arm in arms:
        out[arm] = {}
        for kind, distance, n_pairs, _ in cells:
            st = _cell(per_arm, arm, kind, distance, n_pairs)
            if st is None:
                continue
            out[arm].setdefault(kind, {}).setdefault(str(distance), {})[str(n_pairs)] = st
    return out


def print_table(title: str, row_names: Sequence[str], col_names: Sequence[str],
                get) -> None:
    w = max([len(r) for r in row_names] + [4]) + 2
    cw = max([len(c) for c in col_names] + [10]) + 3
    print(f"\n{title}")
    print(" " * w + "".join(f"{c:>{cw}}" for c in col_names))
    for r in row_names:
        cells_txt = []
        for c in col_names:
            v = get(r, c)
            cells_txt.append(f"{v:>{cw}}" if v is not None else f"{'-':>{cw}}")
        print(f"{r:<{w}}" + "".join(cells_txt))


def print_report(agg: dict, arms: Sequence[str], distances: Sequence[int],
                 pairs: Sequence[int], controls: Sequence[str]) -> None:
    for p in pairs:
        for kind, label in (("overwrite", "ARM A overwrite (same key, NEW value; query after re-binding)"),
                            ("degraded", "ARM B degraded cue (1-2 bytes changed, no 8-gram matches)")):
            def get(arm, d, kind=kind, p=p):
                st = agg.get(arm, {}).get(kind, {}).get(str(d), {}).get(str(p))
                return None if st is None else f"{st['ce']:.3f}/{100*st['acc']:4.1f}%"
            print_table(f"{label}  pairs={p}   CE / acc", list(arms),
                        [str(d) for d in distances], get)

    if "adjacent" in controls:
        def get_adj(arm, p):
            st = agg.get(arm, {}).get("adjacent", {}).get("0", {}).get(str(p))
            return None if st is None else f"{st['ce']:.3f}/{100*st['acc']:4.1f}%"
        print_table("CONTROL adjacent (value in the 128-byte window)  CE / acc",
                    list(arms), [str(p) for p in pairs], get_adj)

    if "nopair" in controls:
        for p in pairs:
            def get_np(arm, d, p=p):
                st = agg.get(arm, {}).get("nopair", {}).get(str(d), {}).get(str(p))
                return None if st is None else f"{st['ce']:.3f}/{100*st['acc']:4.1f}%"
            print_table(f"CONTROL nopair (no bindings at all: the unguessable floor)  pairs={p}",
                        list(arms), [str(d) for d in distances], get_np)


def _fmt_delta(st: dict) -> str:
    lo, hi = st["dce_ci95"]
    return (f"dCE={st['dce']:+.4f} [{lo:+.4f},{hi:+.4f}] "
            f"dACC={100*st['dacc']:+.2f}pp winCE={100*st['dce_win_rate']:.0f}% n={st['n_pairs_observations']}")


def print_verdict(adj: dict) -> None:
    print("\n" + "=" * 78)
    print("ADJUDICATION (pre-registered falsifiers)")
    print("=" * 78)
    if adj["verdict"] in ("SKIPPED", "INCONCLUSIVE_CONTROLS"):
        # no falsifier was computed, so there is nothing to print but the reason
        print(f"{adj['verdict']}: {adj['reason']}")
        print("=" * 78)
        return
    gate = adj["validity"]["readout_gate"]
    print(f"readout gate ({adj['levels_arm']}): adjacent CE {gate['adjacent_ce']:.3f} vs "
          f"nopair CE {gate['nopair_ce']:.3f} -> lift {gate['lift_ce']:+.3f} "
          f"({'PASS' if gate['passed'] else 'FAIL'})")
    print(f"\nArm B degraded cue, distances {adj['band']}:")
    for name in ("B_levels_vs_base", "B_levels_vs_idxr",
                 "B_levels_index_vs_base", "B_levels_index_vs_idxr"):
        st = adj["conditions"].get(name)
        if st is None:
            continue
        print(f"  {name:<32} {_fmt_delta(st)}  {'PASS' if st['passed'] else 'FAIL'}")
    print("\nArm A overwrite, all distances:")
    for name in [k for k in adj["conditions"] if k.startswith("A_")]:
        st = adj["conditions"][name]
        print(f"  {name:<32} {_fmt_delta(st)}  {'PASS' if st['passed'] else 'FAIL'}")
    print(f"\nVERDICT: {adj['verdict']} — {adj['reason']}")
    if adj["verdict"] in ("REMOVE", "INCONCLUSIVE_READOUT"):
        print("\nCaveat (do not skip this line):")
        print("  " + CAVEATS[0])
    print("=" * 78)


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def run_self_test(*, model_check: bool = True, device: str = "cpu",
                  ckpt_dir: str = "/data/ornith-byte") -> bool:
    """Verify the generator, the index-defeat premise, the mask and the metric."""
    results: List[Tuple[str, bool, str]] = []

    def case(name: str):
        def deco(fn):
            try:
                fn()
                results.append((name, True, ""))
                print(f"  ok   {name}")
            except Exception as exc:  # noqa: BLE001 - a self-test reports, never crashes
                results.append((name, False, f"{type(exc).__name__}: {exc}"))
                print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
            return fn
        return deco

    print("masked-MQAR self-test")
    filler = Filler.synthetic(200_000, seed=0)
    cfg = dict(marker=MARKER_ID, key_len=16, val_len=16, byte_lo=PAYLOAD_LO,
               byte_hi=PAYLOAD_HI, cue_mode="spread", jitter=64, payload_mode="random")

    @case("determinism: same key -> identical stream")
    def _determinism():
        a = build_stream("degraded", 128, 4, trial=3, filler=filler, **cfg)
        b = build_stream("degraded", 128, 4, trial=3, filler=filler, **cfg)
        assert torch.equal(a.ids, b.ids), "ids differ"
        assert torch.equal(a.score_pos, b.score_pos), "mask differs"
        c = build_stream("degraded", 128, 4, trial=4, filler=filler, **cfg)
        assert not torch.equal(a.ids, c.ids), "different trials produced the same stream"

    @case("layout: records inside the stream, no overlaps, markers in place")
    def _layout():
        for kind in ("overwrite", "degraded", "adjacent", "nopair"):
            s = build_stream(kind, 256, 8, trial=1, filler=filler, **cfg)
            T = s.length
            assert s.meta["stream_len"] == T
            for q in s.queries:
                assert s.ids[0, q.marker_pos].item() == MARKER_ID, "marker byte wrong"
                assert s.ids[0, q.cue_pos:q.cue_pos + 16].tolist() == list(q.cue)
                assert s.ids[0, q.value_pos:q.value_pos + 16].tolist() == list(q.value)
                assert q.value_pos + 16 <= T and q.cue_pos >= 1
            spans = s.meta["spans"]
            for (a0, a1, la), (b0, b1, lb) in zip(spans, spans[1:]):
                assert a1 <= b0, f"{la}/{lb} overlap"

    @case("mask: exactly n_pairs*val_len scored bytes, all distinct, targets correct")
    def _mask():
        for kind in ("overwrite", "degraded", "adjacent"):
            s = build_stream(kind, 512, 6, trial=2, filler=filler, **cfg)
            assert s.n_bytes == 6 * 16, f"{kind}: {s.n_bytes} scored bytes"
            assert int(s.score_pos.max()) < s.length
            assert not torch.isin(s.score_pos, torch.tensor([q.marker_pos for q in s.queries])).any()
            for q in s.queries:
                got = s.ids[0, q.value_pos:q.value_pos + 16].tolist()
                assert got == list(q.value), "scored byte is not the expected value"
            # the scored positions are exactly the query values, nothing else
            expected = sorted(p for q in s.queries for p in range(q.value_pos, q.value_pos + 16))
            assert sorted(s.score_pos.tolist()) == expected

    @case("Arm A: key bound twice, query answers with the SECOND value")
    def _overwrite_truth():
        s = build_stream("overwrite", 128, 8, trial=0, filler=filler, **cfg)
        assert s.meta["n_bindings"] == 16, s.meta["n_bindings"]
        assert len({q.key for q in s.queries}) == 8, "keys are not shared between the waves"
        # scan the stream for every binding and confirm the answer is the LAST one
        found: Dict[Tuple[int, ...], List[Tuple[int, Tuple[int, ...]]]] = {}
        for start, end, label in s.meta["spans"]:
            if label.startswith("bindkey"):
                key = tuple(s.ids[0, start:end].tolist())
                val_start = end + 0
                val = tuple(s.ids[0, val_start:val_start + 16].tolist())
                found.setdefault(key, []).append((start, val))
        assert len(found) == 8, len(found)
        for q in s.queries:
            assert len(found[q.key]) == 2, "a key was not re-bound"
            order = sorted(found[q.key])
            assert order[0][1] != order[1][1], "the re-binding did not change the value"
            assert tuple(q.value) == order[1][1], "query does not expect the newest value"
            assert order[1][0] > order[0][0]
        # two waves: every first binding precedes every re-binding
        firsts = [p for q in s.queries for p, _ in found[q.key][:1]]
        seconds = [sorted(found[q.key])[1][0] for q in s.queries]
        assert max(firsts) < min(seconds), "a re-binding landed before a first binding"

    @case("Arm B: 1-2 corrupted bytes, every 8-gram of the cue destroyed")
    def _degraded():
        for K, want in ((8, 1), (12, 1), (16, 2)):
            c = dict(cfg, key_len=K)
            s = build_stream("degraded", 128, 4, trial=0, filler=filler, **c)
            sites = [p for p, _ in s.queries[0].corrupt]
            assert len(sites) == want, f"K={K}: {len(sites)} corruption sites, expected {want}"
            for q in s.queries:
                diff = [i for i in range(K) if q.cue[i] != q.key[i]]
                assert sorted(diff) == sorted(sites), f"cue differs at {diff}, sites {sites}"
                assert s.meta["clean_ngrams"] == 0, "an 8-gram of the cue survived"
            # contiguous mode intentionally leaves clean 8-grams (the ablation)
            c2 = dict(cfg, key_len=16, cue_mode="contiguous")
            s2 = build_stream("degraded", 128, 4, trial=0, filler=filler, **c2)
            assert s2.meta["clean_ngrams"] == 7, (
                f"contiguous mode should leave 7 clean 8-grams, got {s2.meta['clean_ngrams']}")

    @case("Arm B premise: no index hit for ANY cue 8-gram (and contiguous does hit)")
    def _index_defeat():
        from index2 import RollingIndex
        K = 16
        s = build_stream("degraded", 128, 4, trial=0, filler=filler, **cfg)
        q = s.queries[0]
        key = list(q.key)
        # the tile that holds the binding: one marker, key, value
        tile = tuple([MARKER_ID] + key + list(q.value))
        assert len(tile) >= 8
        idx = RollingIndex(ngram=NGRAM, per_key_cap=2)
        idx.add_tile(tile, torch.zeros(8))
        cue = list(q.cue)
        hits = [i for i in range(K - NGRAM + 1)
                if idx.lookup(tuple(cue[i:i + NGRAM])) is not None]
        assert not hits, f"cue 8-grams still match the index at {hits}"
        # the ablation: contiguous corruption leaves matching grams
        s2 = build_stream("degraded", 128, 4, trial=0, filler=filler,
                          **dict(cfg, cue_mode="contiguous"))
        q2 = s2.queries[0]
        idx2 = RollingIndex(ngram=NGRAM, per_key_cap=2)
        idx2.add_tile(tuple([MARKER_ID] + list(q2.key) + list(q2.value)), torch.zeros(8))
        cue2 = list(q2.cue)
        hits2 = [i for i in range(K - NGRAM + 1)
                 if idx2.lookup(tuple(cue2[i:i + NGRAM])) is not None]
        assert hits2, "contiguous corruption should still match some 8-grams"

    @case("Arm A premise: the shipped index returns the NEWEST binding, oldest policy the first")
    def _overwrite_premise():
        from index2 import RollingIndex
        idx = RollingIndex(ngram=NGRAM, per_key_cap=2)
        old, new = torch.zeros(8), torch.ones(8)
        key = tuple(range(0, 16))
        idx.add_tile(key + (7,) * 16, old)           # first binding
        idx.add_tile(key + (9,) * 16, new)           # re-binding
        assert torch.equal(idx.lookup(key[-8:]), new), "shipped index is not newest-wins"
        oldest = _oldest_index_class()(ngram=NGRAM, per_key_cap=2)
        oldest.add_tile(key + (7,) * 16, old)
        oldest.add_tile(key + (9,) * 16, new)
        assert torch.equal(oldest.lookup(tuple(key)), old), "oldest policy does not return the first"

    @case("distance floor: measured cue distance >= label; 64 is in-window, 128 is not")
    def _distances():
        for d in (128, 256, 512, 1024):
            for kind in ("overwrite", "degraded"):
                s = build_stream(kind, d, 4, trial=0, filler=filler, **cfg)
                assert s.meta["min_dist"] >= d, f"{kind} d={d}: min_dist={s.meta['min_dist']}"
                n_bind = 8 if kind == "overwrite" else 4
                bound = (n_bind - 1) * 33 + (4 - 1) * 33
                assert s.meta["max_dist"] - s.meta["min_dist"] <= bound, (
                    f"{kind} d={d}: spread {s.meta['max_dist'] - s.meta['min_dist']} > {bound}")
        # window geometry at the FIRST scored byte: rows p-128..p-1 are visible,
        # so the distance back to the nearest binding byte is cue_len + dist + 1.
        for d, want_inside in ((64, True), (128, False)):
            s = build_stream("degraded", d, 4, trial=0, filler=filler, **cfg)
            first = min(s.queries, key=lambda q: q.cue_pos)
            back = 16 + first.dist + 1
            inside = back <= 128
            assert inside is want_inside, (
                f"distance {d}: nearest binding byte is {back} back, "
                f"expected {'inside' if want_inside else 'outside'} the 128-byte window")

    @case("metric: perfect logits -> CE 0/acc 1; uniform -> CE ln(260), acc 1/260")
    def _metric():
        s = build_stream("degraded", 128, 4, trial=0, filler=filler, **cfg)
        T = s.length
        perfect = torch.full((1, T, VOCAB), -20.0)
        perfect[0, s.score_pos - 1, s.targets] = 20.0
        got = score_logits(perfect, s)
        assert got["ce"] < 1e-3, got["ce"]
        assert got["acc"] == 1.0 and got["exact"] == 1.0, got
        zeros = torch.zeros(1, T, VOCAB)
        got = score_logits(zeros, s)
        assert abs(got["ce"] - math.log(VOCAB)) < 1e-5, got["ce"]
        # all-tie logits: argmax is index 0, so accuracy against payload bytes is 0.
        # The point of this row is the CE, which must equal the uniform entropy.
        assert got["acc"] == 0.0, got["acc"]
        # an untrained random head gives ~1/VOCAB accuracy
        g = torch.Generator().manual_seed(0)
        rnd = torch.randn(1, T, VOCAB, generator=g)
        got = score_logits(rnd, s)
        assert abs(got["acc"] - 1.0 / VOCAB) < 5e-3, got["acc"]

    @case("payload mode text: keys/values are held-out text windows, still unique")
    def _text_payload():
        s = build_stream("overwrite", 128, 6, trial=0, filler=filler,
                         **dict(cfg, payload_mode="text"))
        keys = {q.key for q in s.queries}
        vals = {q.value for q in s.queries}
        assert len(keys) == 6 and len(vals) == 6, (len(keys), len(vals))
        assert not (keys & vals), "a key and a value are the same text window"
        flat = set(filler.buf.tolist())
        assert all(b in flat for q in s.queries for b in q.key + q.value)
        assert s.meta["payload_mode"] == "text"

    @case("mask plumbing: logits outside the scored rows cannot change the result")
    def _plumbing():
        s = build_stream("overwrite", 256, 4, trial=0, filler=filler, **cfg)
        T = s.length
        lg = torch.randn(1, T, VOCAB)
        base = score_logits(lg, s)
        scrambled = lg.clone()
        mask = torch.ones(T, dtype=torch.bool)
        # the rows that matter are score_pos-1 (position p-1 predicts byte p)
        mask[s.score_pos - 1] = False
        scrambled[0, mask, :] = torch.randn(int(mask.sum()), VOCAB)
        other = score_logits(scrambled, s)
        assert abs(base["ce"] - other["ce"]) < 1e-9, (base["ce"], other["ce"])
        # and moving a scored row DOES change it
        scrambled2 = lg.clone()
        p = int(s.score_pos[0])
        scrambled2[0, p - 1, :] = torch.randn(VOCAB)
        assert abs(score_logits(scrambled2, s)["ce"] - base["ce"]) > 1e-9

    @case("cells: no duplicate (kind, distance, pairs) tuples")
    def _cells():
        cells = make_cells(["overwrite", "degraded"], [64, 128], [4, 8], 2, ["adjacent", "nopair"])
        keys = [(k, d, p) for k, d, p, _ in cells]
        assert len(keys) == len(set(keys)), "duplicate cells would silently overwrite results"

    @case("wiring: build_streams forwards every config field (no silent defaults)")
    def _wiring():
        cfg2 = dict(cfg, payload_mode="text", cue_mode="contiguous", jitter=0,
                    key_len=12, val_len=8)
        cells = make_cells(["degraded"], [128], [4], 1, [])
        got = build_streams(cells, filler, cfg2)[("degraded", 128, 4)][0]
        assert got.meta["payload_mode"] == "text", "payload_mode was dropped"
        assert got.meta["cue_mode"] == "contiguous", "cue_mode was dropped"
        assert got.meta["key_len"] == 12 and got.meta["val_len"] == 8
        lead = min(start for start, _, _ in got.meta["spans"])
        assert lead == 32, f"jitter=0 must pin the lead at 32, got {lead}"
        other = build_streams(cells, filler, dict(cfg2, payload_mode="random"))[("degraded", 128, 4)][0]
        assert not torch.equal(got.ids, other.ids), "payload mode did not change the stream"

    if model_check:
        @case("alignment: scoring every position on plain text reproduces runv4's next-byte CE")
        def _alignment():
            spec = ARM_TABLE["base"]
            path = os.path.join(ckpt_dir, spec.file)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} (skip with --self-test-skip-model)")
            model, _ = load_arm(spec, ckpt_dir, device)
            raw = torch.as_tensor(TargetDataset(
                "/data/ornith-byte/targets/val-full", seq_len=1024)[0][0]).long()[None]
            allpos = Stream(ids=raw, score_pos=torch.arange(1, raw.shape[1]),
                            targets=raw[0, 1:], queries=[], cell=("text", 0, 0), trial=0,
                            meta={"val_len": 1})
            with torch.no_grad():
                logits = model(raw.to(device), ids_cpu=raw)
            mine = score_logits(logits, allpos)["ce"]
            ref = float(F.cross_entropy(logits[0, :-1].float(), raw[0, 1:].to(device)))
            assert abs(mine - ref) < 1e-4, f"aligned CE {mine:.6f} != runv4 CE {ref:.6f}"
            assert mine < 6.0, f"plain-text CE {mine:.3f} is implausibly high"
            print(f"       next-byte CE on text {mine:.4f} (runv4 formula {ref:.4f})")

        @case("model: load the shipped base checkpoint and score a real stream")
        def _model():
            spec = ARM_TABLE["base"]
            path = os.path.join(ckpt_dir, spec.file)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} (skip with --self-test-skip-model)")
            model, info = load_arm(spec, ckpt_dir, device)
            s = build_stream("degraded", 128, 2, trial=0, filler=filler, **cfg)
            got = score_stream(model, s, device)
            assert math.isfinite(got["ce"]) and 0.0 <= got["acc"] <= 1.0, got
            assert got["n_bytes"] == 2 * 16 and got["n_queries"] == 2, got
            print(f"       base CE={got['ce']:.3f} acc={100*got['acc']:.1f}% on 2 pairs @128 "
                  f"({info['params']:,} params, {got['ms']:.0f} ms)")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSELF-TEST: {passed}/{len(results)} passed")
    for name, ok, msg in results:
        if not ok:
            print(f"  FAILED {name}: {msg}")
    return passed == len(results)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _ints(text: str) -> List[int]:
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def _strs(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Masked-MQAR earn-or-leave battery for the LOOM delta-rule levels")
    ap.add_argument("--self-test", action="store_true", help="verify data generation, then exit")
    ap.add_argument("--self-test-skip-model", action="store_true",
                    help="self-test without touching a checkpoint")
    ap.add_argument("--ckpt-dir", default="/data/ornith-byte")
    ap.add_argument("--arms", default="base,bank,idxr,levels,levels_index,noforget",
                    help="comma list; 'full' adds the confounded everything-arm")
    ap.add_argument("--levels-arm", default="levels")
    ap.add_argument("--noforget-arm", default="noforget")
    ap.add_argument("--kinds", default="overwrite,degraded")
    ap.add_argument("--distances", default="64,128,256,512,1024")
    ap.add_argument("--pairs", default="4,8,16,32")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--controls", default="adjacent,nopair",
                    help="none | adjacent | nopair | all")
    ap.add_argument("--key-len", type=int, default=16)
    ap.add_argument("--val-len", type=int, default=16)
    ap.add_argument("--cue-corrupt", default="spread", choices=["spread", "contiguous"])
    ap.add_argument("--payload-mode", default="random", choices=["random", "text"],
                    help="random = the task (unguessable values); text = diagnostic that separates "
                         "'no recall circuit' from 'random bytes are out of distribution'")
    ap.add_argument("--jitter", type=int, default=64,
                    help="max random extra bytes added to the lead and the gap (0 disables)")
    ap.add_argument("--marker", type=int, default=MARKER_ID)
    ap.add_argument("--byte-lo", type=int, default=PAYLOAD_LO)
    ap.add_argument("--byte-hi", type=int, default=PAYLOAD_HI)
    ap.add_argument("--filler-split", default="val", choices=["val", "train", "synthetic"])
    ap.add_argument("--filler-bytes", type=int, default=262_144)
    ap.add_argument("--index-policy", default="newest", choices=["newest", "oldest"],
                    help="diagnostic: force the rolling index to answer with the oldest snapshot")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--margin-ce", type=float, default=0.05)
    ap.add_argument("--margin-acc", type=float, default=0.01)
    ap.add_argument("--quick", action="store_true",
                    help="trials=2, distances 128/256/512, controls=adjacent only")
    ap.add_argument("--out", default="/data/ornith-byte/mqar_results.json")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.self_test:
        ok = run_self_test(model_check=not args.self_test_skip_model, device=device,
                           ckpt_dir=args.ckpt_dir)
        return 0 if ok else 1

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    arms = _strs(args.arms)
    unknown = [a for a in arms if a not in ARM_TABLE]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {sorted(ARM_TABLE)}")
    kinds = _strs(args.kinds)
    for k in kinds:
        if k not in DATA_KINDS:
            raise SystemExit(f"--kinds must be a subset of {DATA_KINDS} (controls are separate)")
    distances = _ints(args.distances)
    pairs = _ints(args.pairs)
    controls = [] if args.controls == "none" else (
        ["adjacent", "nopair"] if args.controls == "all" else _strs(args.controls))
    if args.quick:
        args.trials, distances = 2, [128, 256, 512]
        controls = ["adjacent", "nopair"]

    for p in pairs:
        if p not in (4, 8, 16, 32):
            print(f"warning: pairs={p} is outside the pre-registered 4/8/16/32 grid")
    if max(pairs) > 32:
        print("warning: pairs > 32 is above the pre-registered O(d) capacity band")
    if not pairs or not distances:
        raise SystemExit("--pairs and --distances must both be non-empty")
    if args.trials < 1:
        raise SystemExit("--trials must be >= 1")
    if min(pairs) < 1:
        raise SystemExit("--pairs must be >= 1")
    bad_controls = [c for c in controls if c not in ("adjacent", "nopair")]
    if bad_controls:
        raise SystemExit(f"unknown controls {bad_controls}; use adjacent, nopair, all or none")
    if not 0 <= args.marker < VOCAB:
        raise SystemExit(f"--marker must be in [0, {VOCAB})")
    if not 0 <= args.byte_lo < args.byte_hi <= VOCAB:
        raise SystemExit(f"--byte-lo/--byte-hi must satisfy 0 <= lo < hi <= {VOCAB}")
    if args.byte_hi - args.byte_lo < 2:
        raise SystemExit("the payload alphabet needs at least 2 symbols")

    cfg = dict(marker=args.marker, key_len=args.key_len, val_len=args.val_len,
               byte_lo=args.byte_lo, byte_hi=args.byte_hi, cue_mode=args.cue_corrupt,
               jitter=args.jitter, payload_mode=args.payload_mode)

    # ---- filler ------------------------------------------------------------
    if args.filler_split == "synthetic":
        filler = Filler.synthetic(args.filler_bytes, seed=args.seed)
    else:
        path = f"/data/ornith-byte/targets/{args.filler_split}-full"
        filler = Filler.from_shards(path, args.filler_bytes)

    cells = make_cells(kinds, distances, pairs, args.trials, controls)
    streams = build_streams(cells, filler, cfg)
    n_forwards = sum(len(v) for v in streams.values()) * len(arms)

    header = {
        "tool": "loom/mqar.py",
        "stage": "config",
        "device": device,
        "seed": args.seed,
        "arms": arms,
        "kinds": kinds,
        "controls": controls,
        "distances": distances,
        "pairs": pairs,
        "trials": args.trials,
        "cells": len(cells),
        "streams": sum(len(v) for v in streams.values()),
        "forwards": n_forwards,
        "payload_bytes": [args.byte_lo, args.byte_hi],
        "key_len": args.key_len,
        "val_len": args.val_len,
        "cue_corrupt": args.cue_corrupt,
        "payload_mode": args.payload_mode,
        "marker": args.marker,
        "index_policy": args.index_policy,
        "filler": {"split": filler.split, "bytes": len(filler.buf)},
        "caveats": CAVEATS,
    }
    print(json.dumps(header), flush=True)
    print(f"masked MQAR: {len(cells)} cells x {len(arms)} arms = {n_forwards} forwards", flush=True)
    if args.payload_mode == "text":
        print("DIAGNOSTIC MODE: keys/values are held-out text windows, not random bytes. "
              "This measures copy/recall circuits separately from out-of-distribution "
              "shock; it is not the pre-registered task.", flush=True)

    # ---- load arms ---------------------------------------------------------
    models, arm_info = {}, {}
    for name in arms:
        spec = ARM_TABLE[name]
        try:
            model, info = load_arm(spec, args.ckpt_dir, device)
        except FileNotFoundError as exc:
            print(f"ABORT: {exc}", file=sys.stderr)
            return 2
        models[name] = model
        arm_info[name] = info
        print(json.dumps({"stage": "arm_loaded", **info}), flush=True)

    # ---- ETA probe ---------------------------------------------------------
    all_streams = [s for v in streams.values() for s in v]
    probe = sorted(all_streams, key=lambda s: s.length)[len(all_streams) // 2]
    probe_model = models[arms[0]]
    _ = score_stream(probe_model, probe, device)          # warm-up
    t_probe = score_stream(probe_model, probe, device)["ms"]
    est_s = t_probe * n_forwards / 1000.0
    print(f"probe: {t_probe:.0f} ms on a {probe.length}-byte stream -> "
          f"estimated total {est_s/60:.1f} min for {n_forwards} forwards", flush=True)

    # ---- evaluation --------------------------------------------------------
    per_arm: Dict[str, Dict[Tuple[str, int, int], List[dict]]] = {a: {} for a in arms}
    t_start = time.time()
    done = 0
    for arm in arms:
        policy = args.index_policy if arm_info[arm]["arch"] == "v4" else "newest"
        with index_policy(policy):
            for kind, distance, n_pairs, _ in cells:
                key = (kind, distance, n_pairs)
                rows = [score_stream(models[arm], s, device) for s in streams[key]]
                per_arm[arm][key] = rows
                done += 1
                elapsed = time.time() - t_start
                eta = elapsed * (len(cells) * len(arms) - done) / max(1, done)
                ce = statistics.fmean(r["ce"] for r in rows)
                acc = statistics.fmean(r["acc"] for r in rows)
                print(f"  [{arm:<12}] {kind:<9} d={distance:>4} p={n_pairs:>2}  "
                      f"ce={ce:.3f} acc={100*acc:5.1f}%  "
                      f"({done}/{len(cells)*len(arms)}, {elapsed/60:.1f}m elapsed, "
                      f"eta {eta/60:.1f}m)", flush=True)

    # ---- report ------------------------------------------------------------
    agg = aggregate(per_arm, arms, cells)
    print_report(agg, arms, distances, pairs, controls)
    adj = adjudicate(per_arm, arms, args.levels_arm, args.noforget_arm,
                     band=[d for d in (128, 256, 512) if d in distances],
                     margin_ce=args.margin_ce, margin_acc=args.margin_acc)
    print_verdict(adj)

    payload = {
        "stage": "results",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": header,
        "arms": arm_info,
        "aggregate": agg,
        "adjudication": adj,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "per_trial_ce": {arm: {f"{k[0]}|{k[1]}|{k[2]}": [round(r["ce"], 5) for r in v]
                               for k, v in per_arm[arm].items()} for arm in arms},
    }
    try:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
        print(f"\nresults written to {args.out}")
    except OSError as exc:
        print(f"warning: could not write {args.out}: {exc}", file=sys.stderr)
        print(json.dumps({"stage": "results", "aggregate": agg, "adjudication": adj}))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
