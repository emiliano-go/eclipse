"""Eval-contamination probes for runv6/bpb-style evaluation, CPU-only.

1. make_close/make_variant: does the phrase put at [64:128] get stored
   during the SAME forward and retrieved at the query span?
2. Does eval WRITE to the persistent index (under no_grad), so doc i's
   snapshots are retrievable by doc j>i (cross-doc contamination)?
3. Is the no_copy variant contaminated by train-memory / prior-variant
   stores at the query span?
4. Partial-key bug at stream head: do positions 0..6 retrieve with
   zero-padded keys that alias real stored 8-grams?
"""
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402

DEV = "cpu"
torch.manual_seed(0)


class TracedIndex(PersistentIndex):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.retrieve_hits = []
        self.store_marks = {}

    def retrieve(self, keys):
        vals, hit = super().retrieve(keys)
        if hit.any():
            for i, h in enumerate(hit.squeeze(-1).tolist()):
                if h:
                    self.retrieve_hits.append((int(keys[i].item()), self.tick))
        return vals, hit


def build():
    m = Loom6(d=128, layers=8, levels=4, gdn2=True, use_index=True,
              exact_every=4, moe=True, zp=True).to(DEV)
    return m, TracedIndex(table_bits=12, d=128, device=DEV)


def make_close(va_bytes, phrase, put, distance=512, total=960):
    s = va_bytes[:total].clone()
    s[distance:distance + 64] = phrase
    if put:
        s[64:128] = phrase
    return s[None]


def main():
    m, pidx = build()
    va = torch.randint(0, 256, (2048,))
    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)

    # --- probe 1: same-stream put -> retrieval at the query span ---
    s = make_close(va, phrase, put=True)
    keys_all = m.pack_keys(s)
    phrase_keys = set(keys_all[0, 71:128].tolist())   # keys of the put copy
    m(s, ids_cpu=s.cpu(), persistent_index=pidx)
    qk = set(keys_all[0, 512 + 7:576].tolist())       # keys at the query span
    same_stream = qk & phrase_keys
    print(f"P1 same-stream retrieval: {len(same_stream)}/{len(qk)} query keys "
          f"hit entries stored by the put in the SAME forward "
          f"(intended same-stream copy mechanism)")

    # --- probe 1b: no_copy — query keys hit anything? ---
    pidx2 = TracedIndex(table_bits=12, d=128, device=DEV)
    s_nc = make_close(va, phrase, put=False)
    knc = m.pack_keys(s_nc)
    m(s_nc, ids_cpu=s_nc.cpu(), persistent_index=pidx2)
    print(f"P1b no_copy on a FRESH index: {len(pidx2.retrieve_hits)} "
          f"retrieval hits total in-stream (self-retrieval only)")

    # --- probe 2: eval writes mutate the shared index (runv6/bpb pattern) ---
    pidx3 = PersistentIndex(table_bits=12, d=128, device=DEV)
    d0 = torch.randint(0, 256, (1, 512))
    d1 = d0.clone()  # same content as doc0 -> its 8-grams were just stored
    with torch.no_grad():
        m(d0, ids_cpu=d0.cpu(), persistent_index=pidx3)
        seen_before = pidx3.seen.sum().item()
        vals, hit = pidx3.retrieve(m.pack_keys(d1)[0, 300:400])
        hits_after_doc0 = int(hit.sum().item())
    print(f"P2 eval WRITES to the index under no_grad: seen went 0 -> "
          f"{seen_before}; doc1 (same content as doc0) retrieves "
          f"{hits_after_doc0}/100 keys stored by doc0 during eval")

    # --- probe 3: train-filled index hits a val stream's 8-grams ---
    pidx4 = PersistentIndex(table_bits=18, d=128, device=DEV)
    train = torch.randint(0, 4, (1, 4096))  # low-entropy "train text"
    with torch.no_grad():
        m(train, ids_cpu=train.cpu(), persistent_index=pidx4)
    val = torch.randint(0, 4, (1, 2048))
    vals, hit = pidx4.retrieve(m.pack_keys(val)[0, 8:2048])
    rate = hit.mean().item()
    print(f"P3 train-memory contamination: a held-out stream sharing the "
          f"train alphabet retrieves {rate:.2%} of its 8-grams from "
          f"TRAIN snapshots stored in the index (bpb.py loads exactly this "
          f"index state)")

    # --- probe 3b: no_copy query span against the TRAIN-filled index ---
    s_ncq = make_close(va, phrase, put=False)
    kq = m.pack_keys(s_ncq)[0, 512 + 7:576]
    _, hitq = pidx4.retrieve(kq)
    print(f"P3b no_copy vs TRAIN-filled index: {int(hitq.sum().item())}/57 "
          f"query-span keys hit TRAIN snapshots (the no_copy arm is not "
          f"copy-free when the index carries train memory)")

    # --- probe 4: partial keys at stream head alias real 8-grams ---
    pidx5 = PersistentIndex(table_bits=12, d=128, device=DEV)
    # key[p] = (b_p+1)*261^7 + ... + (b_{p-7}+1): byte p is MOST-significant,
    # so a stored 8-gram ending in byte 7 aliases position 0 of a stream
    # that STARTS with byte 7 (its partial key zero-pads the tail with +1s)
    gram = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 7]])
    kgram = m.pack_keys(gram)[0, 7]
    pidx5.store(kgram[None], torch.randn(1, 128))
    head = torch.tensor([[7, 3, 9, 1, 2, 3, 4, 5]])  # a NEW stream starting with byte 7
    khead = m.pack_keys(head)[0, 0]   # partial key at position 0
    _, hit0 = pidx5.retrieve(khead[None])
    print(f"P4 stream-head partial key: position-0 key {khead.item()} vs "
          f"stored 8-gram key {kgram.item()} -> hit={bool(hit0.item())} "
          f"(v4 masked positions 0..6 with a sentinel; v6 does not)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
