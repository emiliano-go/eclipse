"""The LOOM self-improvement loop: WAKE -> NREM -> REM -> COMMIT, with three BPB guards.

This is the loop described in the sleep-cycle design decision: predictive-coding
surprise selects what is rehearsed, cross-domain dreaming produces the synthetic
training material, and held-out bits-per-byte on real (non-generated) bytes
decides whether each phase of the round is kept.

The three guards, and where they sit:

  GUARD A (no forgetting)  held-out BPB must not RISE after NREM consolidation.
                           If it does, the pre-sleep weights are restored
                           (rollback) and the consolidation is discarded.
  GUARD B (no drift)       held-out BPB must IMPROVE after REM dreaming.
                           If it does not, the dreams are discarded and the
                           post-NREM ("N1") weights are restored.
  GUARD C (stopping)       the whole cycle must improve held-out BPB, else the
                           loop stops: this is the minimum of the U-curve
                           (denoising decays, progressive signal forgetting
                           grows, so the risk curve is U-shaped and the right
                           stopping rule is "one round without improvement").

Why this file re-implements REM instead of calling FullSleepCycle.full_cycle:
`full_cycle` runs NREM and REM back to back with no seam, but Guards A and B
must be evaluated BETWEEN them (A after consolidation, B after dreaming). It
also synthesises dreams by perturbing bank summary vectors, whereas the design
calls for cross-domain dreams: token patches taken from maximally distant
regions of the persistent index, concatenated, and continued by the model.
So this file calls `FullSleepCycle.stage1_consolidate` for NREM and does the
cross-domain REM itself, at the `sleep.py` consolidation lr (1e-3). The REM
learning rate is the one place this file departs from `sleep.py`: its
lr_dream=3e-4 costs +0.82 held-out BPB per step on this 3.1M checkpoint
(measured), so the default here is the measured-safe 3e-5 x 2 steps, and
`--rem_lr 3e-4 --rem_steps 4` restores the literal spec value. The measured
landscape for both phases is printed as a `config_note` line at startup.

Everything is printed as one JSON object per phase, so a run can be parsed
line by line. The run also writes a results JSON.

Usage:
  /data/ornith-byte/venv/bin/python loom/self_improve.py
  /data/ornith-byte/venv/bin/python loom/self_improve.py --cycles 3 --wake_steps 8
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from sleep import FullSleepCycle  # noqa: E402
from bpb import compute_bpb  # noqa: E402
from runv4 import plant_random_repeats  # noqa: E402

dev = "cuda"
LN2 = 0.6931471805599453

# The checkpoint's arm_kw is what runv6 trained; loom8_v6.pt does not store it,
# so fall back to the documented "full" arm (identical to bpb.py's fallback).
DEFAULT_ARM = dict(levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True)


# --------------------------------------------------------------------------- #
# output helpers
# --------------------------------------------------------------------------- #
def emit(**kw):
    """One JSON object per phase, flushed so a background job log is live."""
    print(json.dumps(kw), flush=True)


def r4(x):
    return None if x is None else round(float(x), 6)


# --------------------------------------------------------------------------- #
# model / data
# --------------------------------------------------------------------------- #
def fingerprint(path):
    """Identify the checkpoint by content, not by name.

    /data/ornith-byte is shared with concurrent experiment runs, and
    loom8_v6.pt is rewritten in place by runv6.py, so a run must record which
    bytes it actually loaded.
    """
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    return {"sha256_12": h.hexdigest()[:12], "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}


def build_model(ckpt):
    fp = fingerprint(ckpt)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", DEFAULT_ARM)
    model = Loom6(d=128, layers=8, **kw).to(dev)
    sd = ck["model"] if "model" in ck else ck
    model_keys = set(model.state_dict().keys())
    loaded = {k: v for k, v in sd.items() if k in model_keys}
    missing = [k for k in model_keys if k not in sd]
    model.load_state_dict(loaded, strict=False)
    gates = {}
    if hasattr(model, "gates") and "gates" in ck:
        for name, val in ck["gates"].items():
            if name in model.gates.names:
                model.gates.open_(name, value=val)
                gates[name] = r4(val)
    emit(phase="load", ckpt=ckpt, ckpt_fp=fp, arm=ck.get("arm"),
         ckpt_steps=ck.get("steps"), arm_kw=kw, loaded=len(loaded),
         missing=len(missing), gates=gates,
         params=sum(p.numel() for p in model.parameters()),
         device=torch.cuda.get_device_name(0))
    if missing:
        # Loom6 adds pc_head over a graft checkpoint, so a couple of missing
        # keys are expected; a large gap means the file is not this model and
        # every BPB number downstream would be meaningless.
        emit(phase="load_warning", missing_keys=missing[:10],
             n_missing=len(missing),
             note="checkpoint does not fully match the model; BPB numbers are "
                  "not comparable to a complete load")
    return model, ck


def snapshot(model):
    """A private copy of the weights, for the rollback / discard paths."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def restore(model, state):
    model.load_state_dict(state)


def bpb_of(model, va, n_docs=8, tail=1024):
    """The external verifier. eval mode, no index, real held-out bytes."""
    was_training = model.training
    model.eval()
    try:
        bpb, ce, per_doc = compute_bpb(model, va, n_docs=n_docs, tail=tail)
    finally:
        if was_training:
            model.train()
    return float(bpb), float(ce), per_doc


class _OffsetDocs:
    """Index-shifted view of a TargetDataset, for locked-canary evals."""

    def __init__(self, va, lo):
        self.va, self.lo = va, lo

    def __getitem__(self, i):
        return self.va[i + self.lo]

    def __len__(self):
        return len(self.va) - self.lo


def paired_deltas(pd_before, pd_after, docs=None):
    """Per-doc paired BPB deltas (after - before), optionally doc-restricted.
    Between-doc variance is huge; paired differencing removes it (LOOM.md 47)."""
    bd = {d["doc"]: d["bpb"] for d in pd_before}
    out = []
    for d in pd_after:
        if d["doc"] in bd and (docs is None or d["doc"] in docs):
            out.append(d["bpb"] - bd[d["doc"]])
    return out


def guard_b_stats(deltas):
    """(mean, one-sigma lower bound, worst-doc delta, n) for Guard B."""
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    arr = np.asarray(deltas)
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, mean + sem, float(arr.max()), n


# --------------------------------------------------------------------------- #
# WAKE: a batch of real data, with surprise-gated bank writes
# --------------------------------------------------------------------------- #
def per_tile_surprise(logits, ids, tiles):
    """CE over each tile's continuation bytes: the model's surprise per tile.

    Tile 0 has no preceding byte, so it is scored on positions 1..t1-1; every
    other tile is scored on t0..t1-1 predicted from position t0-1.
    """
    out = []
    for t0, t1 in tiles:
        if t0 == 0:
            preds = logits[:, 0:t1 - 1].reshape(-1, 260).float()
            targets = ids[:, 1:t1].reshape(-1)
        else:
            preds = logits[:, t0 - 1:t1 - 1].reshape(-1, 260).float()
            targets = ids[:, t0:t1].reshape(-1)
        out.append(float(F.cross_entropy(preds, targets)))
    return out


def wake_phase(model, pidx, tr, rng, steps, lr, batch, seq_len, pc_weight,
               surprise_frac):
    """Train on real bytes; keep the bank summaries of the surprising tiles."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    ces, pcs = [], []
    kept_entries, all_surprise, threshold = [], [], None
    t0 = time.time()
    for _ in range(steps):
        docs = rng.integers(0, len(tr), batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:seq_len] for i in docs])
        ids = plant_random_repeats(ids, rng, 0.3).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, bank_reads = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                 ids[:, 1:].reshape(-1))
            pc = model.predictive_coding_loss(bank_reads)
            loss = ce + pc_weight * pc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ces.append(float(ce.detach()))
        pcs.append(float(pc.detach()))
        # surprise-gated bank writes, measured on the batch just processed
        tiles = [(a, min(a + model.tile, seq_len)) for a in range(0, seq_len, model.tile)]
        n = min(len(tiles), len(bank_reads))
        sur = per_tile_surprise(logits.detach(), ids, tiles[:n])
        all_surprise = sur
    if all_surprise:
        s = torch.tensor(all_surprise)
        # keep the most surprising `surprise_frac` of the tiles
        threshold = float(torch.quantile(s, max(0.0, 1.0 - surprise_frac)))
        for i, val in enumerate(all_surprise):
            if val >= threshold:
                kept_entries.append(bank_reads[i].detach().float())
    emit(phase="wake", steps=steps, lr=lr, ce_first=r4(ces[0]), ce_last=r4(ces[-1]),
         pc_last=r4(pcs[-1]), bank_tiles=len(bank_reads), surprise_thr=r4(threshold),
         kept=len(kept_entries), sec=r4(time.time() - t0))
    return kept_entries


# --------------------------------------------------------------------------- #
# REM: cross-domain dreams from maximally distant index regions
# --------------------------------------------------------------------------- #
def slot_centroid(model, patch, size):
    """Which region of the persistent index this patch writes to (circular mean
    of its 8-gram hashed slots). This is the address-space coordinate the
    dream's two halves are chosen to separate."""
    with torch.no_grad():
        keys = model.pack_keys(patch.to(dev).long()[None]).reshape(-1)
        slots = (keys % size).float()
    ang = 2.0 * math.pi * slots / size
    c = torch.atan2(ang.sin().mean(), ang.cos().mean())
    frac = (float(c) + 2.0 * math.pi) / (2.0 * math.pi)
    return int(round((frac % 1.0) * size)) % size


def circ_dist(a, b, size):
    d = abs(int(a) - int(b))
    return int(min(d, size - d))


def pick_patch(tr, rng, patch_len, seq_len=1024):
    i = int(rng.integers(0, len(tr)))
    off = int(rng.integers(0, max(1, seq_len - patch_len)))
    p = torch.as_tensor(tr[i][0])[off:off + patch_len]
    return p, i, off


def build_dream_prefixes(model, pidx, tr, rng, n_dreams, patch_len, n_cand):
    """Each dream = two patches from maximally distant index regions.

    The anchor patch is random; the partner is the best of `n_cand` random
    candidates by circular distance between the two patches' index regions,
    so the splice joins content the model would never see adjacent.
    """
    size = pidx.size
    prefixes, meta = [], []
    for _ in range(n_dreams):
        a, ia, oa = pick_patch(tr, rng, patch_len)
        ca = slot_centroid(model, a, size)
        best = None
        for _c in range(n_cand):
            b, ib, ob = pick_patch(tr, rng, patch_len)
            d = circ_dist(ca, slot_centroid(model, b, size), size)
            if best is None or d > best[0]:
                best = (d, b, ib, ob)
        d, b, ib, ob = best
        prefixes.append(torch.cat([a, b]))
        meta.append({"doc_a": ia, "off_a": oa, "doc_b": ib, "off_b": ob,
                     "slot_gap": int(d), "slot_gap_frac": r4(d / size)})
    return torch.stack(prefixes).to(dev), meta


def sample_continuations(model, pidx, prefixes, n_new, temp, topk, gen):
    """Autoregressive continuation, all dreams generated in lockstep.

    Greedy would collapse to the same string for every dream, so this samples
    top-k after temperature scaling.
    """
    model.eval()
    cur = prefixes.clone()
    L = cur.shape[1]
    with torch.no_grad():
        for _ in range(n_new):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _br = model(cur, ids_cpu=cur.cpu(), persistent_index=pidx)
            last = logits[:, -1].float() / max(temp, 1e-6)
            v, idx = last.topk(min(topk, last.shape[-1]), dim=-1)
            probs = torch.softmax(v, dim=-1)
            pick = torch.multinomial(probs, 1, generator=gen)
            nxt = idx.gather(-1, pick)
            cur = torch.cat([cur, nxt], dim=1)
    return cur[:, L:]


def dream_scores(model, pidx, dreams):
    """Importance = the dream's own CE under the current weights."""
    model.eval()
    out = []
    with torch.no_grad():
        for d in dreams:
            ids = d[None].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, br = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
                ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
            out.append(float(ce))
    return out


def rem_finetune(model, pidx, dreams, idxs, steps, lr, pc_weight):
    """Fine-tune the selected dreams with the same objective as WAKE.

    The batch mixes freshly generated dreams (on GPU) with replayed corpus
    dreams (on CPU), so every sequence is normalised to CPU/long first and
    cropped to the shortest length before the stack.
    """
    if not idxs:
        return {"steps": 0, "ce_first": None, "ce_last": None}
    seqs = [dreams[i].detach().to("cpu").long().reshape(-1) for i in idxs]
    L = min(int(s.numel()) for s in seqs)
    batch = torch.stack([s[:L] for s in seqs]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    ces = []
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, br = model(batch, ids_cpu=batch.cpu(), persistent_index=pidx)
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                 batch[:, 1:].reshape(-1))
            loss = ce + pc_weight * model.predictive_coding_loss(br)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ces.append(float(ce.detach()))
    return {"steps": steps, "ce_first": r4(ces[0]), "ce_last": r4(ces[-1])}


# --------------------------------------------------------------------------- #
# the persistent dream corpus (append only, never replace)
# --------------------------------------------------------------------------- #
def load_corpus(path):
    if not os.path.exists(path):
        return [], []
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        return list(obj.get("dreams", [])), list(obj.get("meta", []))
    return list(obj), []


def fit_len(seq, L):
    """Tile a sequence cyclically (or crop it) to exactly L tokens."""
    seq = seq.detach().cpu().long().reshape(-1)
    if seq.numel() == 0:
        return torch.zeros(L, dtype=torch.long)
    if seq.numel() >= L:
        return seq[:L].clone()
    reps = (L + seq.numel() - 1) // seq.numel()
    return seq.repeat(reps)[:L].clone()


def append_corpus(path, dreams, meta, L):
    existing, existing_meta = load_corpus(path)
    for d in dreams:
        existing.append(fit_len(d, L))
    existing_meta.extend(meta)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"dreams": existing, "meta": existing_meta, "len": L}, tmp)
    os.replace(tmp, path)
    return len(existing), len(existing_meta)


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v6.pt")
    ap.add_argument("--train", default="/data/ornith-byte/targets/train-full")
    ap.add_argument("--val", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--cycles", type=int, default=5, help="max cycles (default 5)")
    ap.add_argument("--wake_steps", type=int, default=8)
    ap.add_argument("--wake_lr", type=float, default=6e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--surprise_frac", type=float, default=0.5,
                    help="fraction of tiles kept as bank entries")
    ap.add_argument("--n_consolidate_steps", type=int, default=4)
    ap.add_argument("--lr_consolidate", type=float, default=1e-3)
    ap.add_argument("--n_dreams", type=int, default=8)
    ap.add_argument("--patch_len", type=int, default=128)
    ap.add_argument("--n_cand", type=int, default=24,
                    help="candidate partners per dream for the farthest-region pick")
    ap.add_argument("--gen_len", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--top_k", type=int, default=4, help="dreams kept by importance")
    ap.add_argument("--n_random", type=int, default=2, help="extra random dreams")
    ap.add_argument("--rem_steps", type=int, default=2,
                    help="REM finetune steps (sleep.py's lr_dream=3e-4 needs 4, but at "
                         "that lr each step costs ~+0.2 BPB on this 3.1M model; see "
                         "--rem_lr)")
    ap.add_argument("--rem_lr", type=float, default=3e-5,
                    help="REM finetune lr. sleep.py's lr_dream=3e-4 is 10x too high here: "
                         "measured held-out BPB delta for one step is +0.82 at 3e-4, "
                         "+0.054 at 1e-4, -0.006 at 3e-5. Pass 3e-4 to reproduce the "
                         "spec value; Guard B will discard every cycle.")
    ap.add_argument("--replay_dreams", type=int, default=8,
                    help="previously committed dreams replayed in each REM finetune")
    ap.add_argument("--dream_corpus", default="/data/ornith-byte/dreams/corpus.pt")
    ap.add_argument("--out", default="/data/ornith-byte/self_improve_results.json")
    ap.add_argument("--n_docs", type=int, default=32,
                    help="dev pool for guard verdicts; 8 is noise-limited at "
                         "the 0.01 BPB scale (LOOM.md 46/47)")
    ap.add_argument("--guard_eps", type=float, default=0.005,
                    help="Guard B accepts only if the paired-mean lower bound "
                         "beats -eps (0 accepts pure noise)")
    ap.add_argument("--worst_tol", type=float, default=0.005,
                    help="Guard B worst-doc tolerance: no single dev doc may "
                         "regress beyond this (blocks memorize-a-few Goodhart)")
    ap.add_argument("--canary_docs", type=int, default=16)
    ap.add_argument("--canary_every", type=int, default=10)
    ap.add_argument("--nrem", action=argparse.BooleanOptionalAction, default=False,
                    help="NREM consolidation is DESTRUCTIVE at every lr (read_proj "
                         "wrecks; Guard A rolled back 100% of cycles). Off by "
                         "default; gains come from WAKE and REM (LOOM.md 47.1)")
    ap.add_argument("--min_delta", type=float, default=0.0,
                    help="Guard C needs at least this much BPB improvement to continue")
    ap.add_argument("--budget_sec", type=float, default=840.0,
                    help="wall-clock stop so the run stays under 15 minutes")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    t_start = time.time()
    tr = TargetDataset(a.train, seq_len=a.seq_len)
    va = TargetDataset(a.val, seq_len=a.seq_len)
    emit(phase="data", train_docs=len(tr), val_docs=len(va), seq_len=a.seq_len)

    model, _ck = build_model(a.ckpt)
    pidx = PersistentIndex(table_bits=18, d=128, device=dev)

    # 1/2. the "before" number
    bpb_ref, ce_ref, _pd = bpb_of(model, va, a.n_docs)
    emit(phase="baseline", bpb=r4(bpb_ref), ce=r4(ce_ref), docs=a.n_docs,
         tail=a.seq_len)

    # The two learning rates are where sleep.py's defaults do not transfer to
    # this checkpoint. Emitting the measured landscape makes the choice auditable
    # and every value reproducible from the command line.
    emit(phase="config_note",
         nrem={
             "lr_consolidate": a.lr_consolidate,
             "source": "sleep.py default, kept",
             "measured_bpb_delta_4steps": {"1e-3": 0.153, "1e-4": 0.158,
                                           "1e-5": 0.0014},
             "mechanism": "stage1_consolidate trains slow.read_proj toward "
                          "reproducing the bank vectors (MSE); that moves the "
                          "readout 41% away from the LM objective, so BPB rises "
                          "at every lr and Guard A rolls it back.",
         },
         rem={
             "rem_lr": a.rem_lr, "rem_steps": a.rem_steps,
             "source": "MEASURED, not sleep.py's lr_dream=3e-4",
             "measured_bpb_delta_1step": {"3e-4": 0.819, "1e-4": 0.054,
                                          "3e-5": -0.006, "1e-5": -0.004},
             "measured_bpb_delta_at_3e-5_by_steps": {"1": -0.0073, "2": -0.0031,
                                                     "3": 0.0025, "4": 0.0091},
             "note": "at sleep.py's 3e-4 one REM step costs +0.82 BPB, so Guard B "
                     "would discard every cycle; the measured safe range is "
                     "1e-5..1e-4 with 1-2 steps. Use --rem_lr 3e-4 --rem_steps 4 "
                     "to run the literal spec values.",
         },
         verifier={
             "n_docs": a.n_docs,
             "note": "the 8-doc protocol's point estimates move at the 0.01 scale, "
                     "so guard deltas below ~0.01 are not resolved. On 32 docs the "
                     "same REM updates read +0.005..+0.017 (consistently harmful) "
                     "where 8 docs gave both signs. Use --n_docs 32 for ~4x the "
                     "eval cost and a less noisy verdict.",
         })

    cycles = []
    bpb_cur = bpb_ref
    stop_reason = None
    best_bpb = bpb_ref
    guard_a_rollbacks = 0
    guard_b_keeps = 0
    guard_b_discards = 0
    pool = list(range(a.n_docs))
    halves = [set(pool[: a.n_docs // 2] or pool),
              set(pool[a.n_docs // 2:] or pool)]
    canary_lo = a.n_docs  # locked: NEVER used in any accept/reject
    canary_ref = None

    for cyc in range(1, a.cycles + 1):
        elapsed = time.time() - t_start
        if elapsed > a.budget_sec:
            stop_reason = "time_budget"
            emit(phase="budget_stop", cycle=cyc, elapsed=r4(elapsed),
                 budget_sec=a.budget_sec)
            break
        bpb_cycle_start = bpb_cur
        emit(phase="cycle_start", cycle=cyc, bpb_before=r4(bpb_cycle_start),
             elapsed=r4(elapsed))

        # ---- 3. save the checkpoint state (rollback point) ----
        # The pre-sleep snapshot is taken AFTER wake: Guard A's question is
        # "did consolidation hurt?", so its baseline is the woken model.
        # ---- 4. WAKE ----
        bank_entries = wake_phase(model, pidx, tr, rng, a.wake_steps, a.wake_lr,
                                  a.batch, a.seq_len, a.pc_weight, a.surprise_frac)
        bpb_wake, ce_wake, _pd_wake = bpb_of(model, va, a.n_docs)
        emit(phase="wake_bpb", cycle=cyc, bpb=r4(bpb_wake), ce=r4(ce_wake),
             delta_vs_cycle_start=r4(bpb_wake - bpb_cycle_start))

        pre_sleep_state = snapshot(model)  # the rollback point for Guard A
        bpb_before_sleep = bpb_wake

        # ---- 5a. NREM: consolidate the bank into the delta state ----
        if not a.nrem:
            emit(phase="nrem", cycle=cyc, consolidated=0, steps=0,
                 note="NREM disabled by default: destructive at every lr "
                      "(LOOM.md 47.1); gains come from WAKE and REM")
            bpb_nrem = bpb_before_sleep
            nrem_loss = []
            bpb_after_a = bpb_before_sleep
            emit(phase="guard_a", cycle=cyc, verdict="skipped",
                 action="NREM off; pre-sleep weights kept")
        elif not bank_entries:
            emit(phase="nrem", cycle=cyc, consolidated=0, steps=0,
                 note="no bank entries kept; consolidation skipped")
            bpb_nrem = bpb_before_sleep
            nrem_loss = []
        else:
            sleeper = FullSleepCycle(model, lr_consolidate=a.lr_consolidate,
                                     lr_dream=a.rem_lr)
            t_n = time.time()
            nrem = sleeper.stage1_consolidate(bank_entries,
                                              n_steps=a.n_consolidate_steps)
            nrem_loss = nrem.get("loss", [])
            bpb_nrem, _, _ = bpb_of(model, va, a.n_docs)
            emit(phase="nrem", cycle=cyc, consolidated=nrem.get("consolidated"),
                 steps=nrem.get("steps"), loss_first=r4(nrem_loss[0]) if nrem_loss else None,
                 loss_last=r4(nrem_loss[-1]) if nrem_loss else None,
                 bpb_before=r4(bpb_before_sleep), bpb_after=r4(bpb_nrem),
                 sec=r4(time.time() - t_n))

        # ---- GUARD A ---- (only reached when NREM ran)
        if a.nrem and bpb_nrem > bpb_before_sleep:
            restore(model, pre_sleep_state)
            guard_a_rollbacks += 1
            bpb_after_a = bpb_before_sleep
            emit(phase="guard_a", cycle=cyc, verdict="rollback",
                 bpb_before=r4(bpb_before_sleep), bpb_after=r4(bpb_nrem),
                 delta=r4(bpb_nrem - bpb_before_sleep),
                 action="restored pre-sleep weights; consolidation discarded")
        elif a.nrem:
            bpb_after_a = bpb_nrem
            emit(phase="guard_a", cycle=cyc, verdict="pass",
                 bpb_before=r4(bpb_before_sleep), bpb_after=r4(bpb_nrem),
                 delta=r4(bpb_nrem - bpb_before_sleep), action="kept consolidation")

        # ---- 5b. REM: cross-domain dreams, score, fine-tune ----
        n1_state = snapshot(model)  # the "N1" weights Guard B may fall back to
        bpb_n1, _, pd_n1 = bpb_of(model, va, a.n_docs)
        active = halves[(cyc - 1) % 2]  # verdict half; roles swap each cycle
        t_r = time.time()
        prefixes, dream_meta = build_dream_prefixes(
            model, pidx, tr, rng, a.n_dreams, a.patch_len, a.n_cand)
        cont = sample_continuations(model, pidx, prefixes, a.gen_len, a.temp,
                                    a.topk, gen)
        dreams = [torch.cat([p, c], dim=-1) for p, c in zip(prefixes, cont)]
        dream_len = int(dreams[0].numel())

        scores = dream_scores(model, pidx, dreams)
        order = sorted(range(len(dreams)), key=lambda i: scores[i])
        selected = set(order[:a.top_k])
        remaining = [i for i in range(len(dreams)) if i not in selected]
        if remaining and a.n_random > 0:
            selected.update(random.sample(remaining, min(a.n_random, len(remaining))))

        # replay: previously committed dreams, so the corpus compounds instead
        # of being a write-only log (append, never replace). The batch is capped
        # at n_dreams sequences so the update magnitude does not grow with the
        # corpus on later cycles.
        corpus_dreams, _corpus_meta = load_corpus(a.dream_corpus)
        corpus_before = len(corpus_dreams)
        replay_slots = max(0, a.n_dreams - len(selected))
        replay_idx = []
        if corpus_dreams and a.replay_dreams > 0 and replay_slots > 0:
            start = int(rng.integers(0, len(corpus_dreams)))
            k = min(a.replay_dreams, replay_slots, len(corpus_dreams))
            replay_idx = [(start + j) % len(corpus_dreams) for j in range(k)]
        replay = [fit_len(corpus_dreams[i], dream_len) for i in replay_idx]
        finetune_batch = [dreams[i] for i in sorted(selected)] + replay

        # fine-tune on a private copy so Guard B can discard the weight change
        dream_pref = snapshot(model)
        ft = rem_finetune(model, pidx, finetune_batch,
                          list(range(len(finetune_batch))), a.rem_steps,
                          a.rem_lr, a.pc_weight)
        emit(phase="rem", cycle=cyc, dreams=a.n_dreams,
             dream_len=dream_len, patch_len=a.patch_len,
             continuation=a.gen_len, gen_sec=r4(time.time() - t_r),
             mean_slot_gap=round(sum(m["slot_gap"] for m in dream_meta) / len(dream_meta), 1),
             mean_slot_gap_frac=r4(np.mean([m["slot_gap_frac"] for m in dream_meta])),
             scores=[r4(s) for s in scores], selected=sorted(selected),
             replayed=len(replay), corpus_before=corpus_before,
             finetune_steps=ft["steps"], ft_ce_first=ft["ce_first"],
             ft_ce_last=ft["ce_last"])
        bpb_rem, _, pd_rem = bpb_of(model, va, a.n_docs)

        # ---- GUARD B ----
        # verifier-resistant (LOOM.md 47): paired per-doc deltas on the
        # ACTIVE HALF only; accept iff the paired-mean lower bound beats
        # -guard_eps AND no single doc regresses beyond worst_tol.
        deltas = paired_deltas(pd_n1, pd_rem, docs=active)
        d_mean, d_lb, d_worst, d_n = guard_b_stats(deltas)
        guard_b_pass = (d_lb < -a.guard_eps) and (d_worst <= a.worst_tol)
        if guard_b_pass:
            guard_b_keeps += 1
            bpb_after_b = bpb_rem
            keep_dreams = [dreams[i].detach().cpu() for i in sorted(selected)]
            emit(phase="guard_b", cycle=cyc, verdict="keep",
                 bpb_before=r4(bpb_n1), bpb_after=r4(bpb_rem),
                 delta=r4(bpb_rem - bpb_n1), action="kept dreams and their finetune",
                 paired_mean=r4(d_mean), paired_lb=r4(d_lb),
                 worst_doc=r4(d_worst), verdict_docs=d_n)
        else:
            guard_b_discards += 1
            restore(model, n1_state)
            bpb_after_b = bpb_n1
            keep_dreams = []
            emit(phase="guard_b", cycle=cyc, verdict="discard",
                 bpb_before=r4(bpb_n1), bpb_after=r4(bpb_rem),
                 delta=r4(bpb_rem - bpb_n1),
                 action="restored N1 weights; dreams discarded",
                 paired_mean=r4(d_mean), paired_lb=r4(d_lb),
                 worst_doc=r4(d_worst), verdict_docs=d_n)

        # ---- locked canary: the Goodhart alarm (LOOM.md 47) ----
        # NEVER used in accept/reject; its drift vs dev is the overfit alarm.
        if cyc % a.canary_every == 0 or cyc == 1:
            c_bpb, _c_ce, _ = compute_bpb(model, _OffsetDocs(va, canary_lo),
                                          a.canary_docs, 1024)
            c_bpb = float(c_bpb)
            if canary_ref is None:
                canary_ref = c_bpb
            emit(phase="canary", cycle=cyc, bpb=r4(c_bpb),
                 canary_drift=r4(c_bpb - canary_ref),
                 dev_bpb=r4(bpb_after_b),
                 dev_canary_gap=r4((bpb_after_b - bpb_ref)
                                   - (c_bpb - canary_ref)),
                 note="locked set; growing dev-vs-canary gap = Goodhart alarm")

        # ---- 5c. COMMIT ----
        if keep_dreams:
            total, total_meta = append_corpus(a.dream_corpus, keep_dreams,
                                              [dream_meta[i] for i in sorted(selected)],
                                              dream_len)
            emit(phase="commit", cycle=cyc, appended=len(keep_dreams),
                 corpus_before=corpus_before, corpus_after=total,
                 corpus_path=a.dream_corpus)
        else:
            emit(phase="commit", cycle=cyc, appended=0,
                 corpus_before=corpus_before, corpus_after=corpus_before,
                 corpus_path=a.dream_corpus, note="nothing kept, corpus unchanged")

        # ---- 6. the "after" number ----
        bpb_after_cycle = bpb_after_b
        emit(phase="cycle_end", cycle=cyc, bpb=r4(bpb_after_cycle),
             bpb_before=r4(bpb_cycle_start),
             delta=r4(bpb_after_cycle - bpb_cycle_start),
             guard_a="rollback" if bpb_nrem > bpb_before_sleep else "pass",
             guard_b="keep" if keep_dreams or bpb_rem < bpb_n1 else "discard",
             elapsed=r4(time.time() - t_start))

        # ---- 7. GUARD C ----
        improved = bpb_after_cycle < (bpb_cycle_start - a.min_delta)
        best_bpb = min(best_bpb, bpb_after_cycle)
        cycles.append({"cycle": cyc, "bpb_before": r4(bpb_cycle_start),
                       "bpb_after_wake": r4(bpb_wake), "bpb_after_nrem": r4(bpb_nrem),
                       "bpb_after_rem": r4(bpb_rem), "bpb_after_cycle": r4(bpb_after_cycle),
                       "delta": r4(bpb_after_cycle - bpb_cycle_start),
                       "guard_a": "rollback" if bpb_nrem > bpb_before_sleep else "pass",
                       "guard_b": "keep" if bpb_rem < bpb_n1 else "discard",
                       "nrem_loss": [r4(x) for x in nrem_loss],
                       "dream_scores": [r4(s) for s in scores],
                       "kept_dreams": len(keep_dreams),
                       "mean_slot_gap": round(sum(m["slot_gap"] for m in dream_meta) / len(dream_meta), 1)})
        bpb_cur = bpb_after_cycle
        if improved:
            emit(phase="guard_c", cycle=cyc, verdict="continue",
                 bpb_before=r4(bpb_cycle_start), bpb_after=r4(bpb_after_cycle),
                 delta=r4(bpb_after_cycle - bpb_cycle_start),
                 best=r4(best_bpb), action="BPB improved; next cycle")
        else:
            stop_reason = "guard_c_no_improvement"
            emit(phase="guard_c", cycle=cyc, verdict="stop",
                 bpb_before=r4(bpb_cycle_start), bpb_after=r4(bpb_after_cycle),
                 delta=r4(bpb_after_cycle - bpb_cycle_start),
                 best=r4(best_bpb),
                 action="U-curve minimum reached: no improvement this cycle")
            break

    if stop_reason is None:
        stop_reason = "max_cycles"

    # ---- summary ----
    final_bpb, final_ce, _ = bpb_of(model, va, a.n_docs)
    corpus_dreams, corpus_meta = load_corpus(a.dream_corpus)
    summary = {
        "phase": "summary",
        "stop_reason": stop_reason,
        "cycles_run": len(cycles),
        "bpb_start": r4(bpb_ref),
        "bpb_final": r4(final_bpb),
        "bpb_best": r4(best_bpb),
        "delta_vs_start": r4(final_bpb - bpb_ref),
        "improved": bool(final_bpb < bpb_ref),
        "guard_a_rollbacks": guard_a_rollbacks,
        "guard_b_keeps": guard_b_keeps,
        "guard_b_discards": guard_b_discards,
        "dream_corpus": {"path": a.dream_corpus, "dreams": len(corpus_dreams),
                         "meta": len(corpus_meta)},
        "config": {"wake_steps": a.wake_steps, "wake_lr": a.wake_lr,
                   "lr_consolidate": a.lr_consolidate,
                   "n_consolidate_steps": a.n_consolidate_steps,
                   "n_dreams": a.n_dreams, "patch_len": a.patch_len,
                   "gen_len": a.gen_len, "rem_steps": a.rem_steps,
                   "rem_lr": a.rem_lr, "top_k": a.top_k,
                   "surprise_frac": a.surprise_frac, "seed": a.seed},
        "cycles": cycles,
        "elapsed_sec": r4(time.time() - t_start),
    }
    emit(**summary)
    try:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)
        emit(phase="results_saved", path=a.out)
    except OSError as e:
        emit(phase="results_save_failed", path=a.out, error=str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
