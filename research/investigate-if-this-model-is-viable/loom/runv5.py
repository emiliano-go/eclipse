"""LOOM v5 driver — phases 0-3 of graft-then-align, JSON per phase.

The model side (identity gates, organ parameter ownership, the gated forward)
lives in ``loom/v5.py``.  This file owns data, probes, the four phases and the
report.  Data loading is the project's existing one: ``TargetDataset`` and the
``ARMS`` flag sets from ``runv4.py``, the stream builder from ``runv2.py``.

Phases
------
0  identity audit    everything frozen, every gate closed; the gated model must
                     reproduce the base's val CE (asserted, not assumed).  Per
                     organ: 20 frozen steps on the training stream, then one
                     reading of the damage at gate 1 (the number the recipe is
                     fixing: "non-identity at graft").
1  per-organ align   one organ trainable, its gate pinned OPEN (a closed gate
                     multiplies the organ's gradient by zero, so it could not
                     learn), loss = KL to the frozen base on ordinary text
                     + <=30% of the organ's own objective.  Gate: val CE with
                     the organ open <= 0.715 AND >=50% of the organ's
                     diagnostic retained.
2  joint training    base at 0.1-0.3x LR with 4-5% warmup, every gate ramped
                     0->1 linearly over the first 100-150 steps, aux weights
                     proportional to the gate, main CE on ordinary text.
3  leave-one-out     re-evaluate with each organ's gate closed; an organ ships
                     only if it was individually neutral in phase 1 and its
                     removal does not improve val CE (i.e. it is not parasitic).

Usage
-----
    python loom/runv5.py --smoke                 # ~1-2 min end-to-end check
    python loom/runv5.py                         # full run, all five organs
    python loom/runv5.py --organs bank,slow      # subset
    python loom/runv5.py --base-ckpt /data/ornith-byte/loom4_base.pt \
                         --base-ce 0.7677 --base-ce-tol 0.01

The base checkpoint the recipe means is the clean window model
(``/data/ornith-byte/loom2_base.pt``, 0.7119 on the 8-doc tail-1024 protocol).
``loom4_base.pt`` also loads, but it was trained on the planted-repeat
curriculum and measures 0.7677, so it needs its own ``--base-ce``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

for _p in ("/home/eclipse/Documents/GitHub/eclipse/src",
           os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from byte_agent.shards import TargetDataset          # noqa: E402
from runv2 import build_stream                       # noqa: E402
from runv4 import ARMS                               # noqa: E402
from v4 import Loom4                                 # noqa: E402
from v5 import (Loom5, ORGAN_ORDER, ORGAN_WHERE, base_parameters,  # noqa: E402
                freeze_all, graft_init, load_base_weights, organ_parameter_ids,
                organ_parameters, unfreeze_organ)

DEV = "cuda"
LOG: list[dict] = []


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------

def emit(event: dict) -> None:
    LOG.append(event)
    print(json.dumps(event, sort_keys=False), flush=True)


def amp():
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if DEV.startswith("cuda") else nullcontext())


def full_ce(logits, ids):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                           ids[:, 1:].reshape(-1))


def masked_ce(logits, ids, mask):
    """CE on the positions selected by ``mask`` (mask is over *targets*)."""
    sel = mask[:, 1:].reshape(-1)
    if not bool(sel.any()):
        return None
    preds = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
    return F.cross_entropy(preds[sel], ids[:, 1:].reshape(-1)[sel])


def kl_to_base(student, base, temp: float = 1.0):
    s = F.log_softmax(student.float() / temp, dim=-1)
    t = F.softmax(base.float() / temp, dim=-1)
    return F.kl_div(s, t, reduction="batchmean") * (temp * temp)


def evaluate_val(model, va, ndocs: int = 8, tail: int = 1024):
    """Val CE with exactly the protocol that gives the base's 0.7119.

    Same math as ``runv2.forward_ce`` (lo = max(T - tail, 1)) without the CUDA
    synchronisation, so it also runs on CPU for the smoke test.
    """
    was_training = model.training
    model.eval()
    per_doc = []
    with torch.no_grad():
        for i in range(min(ndocs, len(va))):
            ids = torch.as_tensor(va[i][0])[None].to(DEV)
            lg = model(ids, ids_cpu=ids.cpu())
            T = ids.shape[1]
            lo = max(T - tail, 1)
            per_doc.append(float(F.cross_entropy(
                lg[:, lo - 1:T - 1].reshape(-1, lg.shape[-1]).float(),
                ids[:, lo:T].reshape(-1))))
    if was_training:
        model.train()
    return float(np.mean(per_doc)), per_doc


def sample_text(tr, rng, args):
    docs = rng.integers(0, len(tr), args.batch)
    return torch.stack([torch.as_tensor(tr[int(i)][0])[:args.stream] for i in docs])


def plant_repeats_tracked(ids, rng, frac, gap=384, plen=64):
    """runv4's random-offset repeat curriculum, plus the mask of what was copied.

    Same generator logic as ``runv4.plant_random_repeats`` (source in the first
    half, destination at least ``gap`` bytes later, 1-2 occurrences, any byte
    alignment) but it returns which destination positions are copies, because
    the organs' own objective is the CE on exactly those positions.
    """
    B, T = ids.shape
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        if rng.random() > frac:
            continue
        src = int(rng.integers(0, T // 2))
        for _ in range(int(rng.integers(1, 3))):
            dst = int(rng.integers(src + gap, T - plen))
            ids[b, dst:dst + plen] = ids[b, src:src + plen]
            mask[b, dst:dst + plen] = True
    return ids, mask


# ---------------------------------------------------------------------------
# probes: the organ's own objective, independent of the training batch
# ---------------------------------------------------------------------------

PROBE_KEYS = ("copy_aligned", "copy_shift", "copy_multi", "text")


class Probes:
    """Fixed far-copy probes (one 1 KB stream each) + an ordinary-text stream.

    The phrase is 64 bytes of *natural* text taken from byte 96 and replanted at
    byte 640 (768/896 for ``copy_multi``): 544 bytes past the source, far beyond
    the 128-byte window, so only a memory organ can carry it.  Natural text
    matters — with random bytes the base scores 15.4 nats on the span, so the
    "own objective" gradient is dominated by unlearning the model's
    overconfidence instead of retrieval, and the aux term drowns the main CE.
    With a natural repeat the base scores ~2.0 nats and memory has ~1.2 nats of
    real headroom to earn.
    """

    def __init__(self, va, at: int = 96, dst: int = 640, plen: int = 64,
                 length: int = 1024):
        self.base = build_stream(va, length).clone()
        self.plen, self.length = plen, length
        self.items = {}
        self._render(at, dst)
        text = build_stream(va, length).clone()
        self.items["text"] = (text[None].to(DEV),
                              torch.ones(1, length, dtype=torch.bool, device=DEV))

    def _render(self, at: int, dst: int) -> None:
        base, plen = self.base, self.plen
        phrase = base[at:at + plen].clone()
        for name, shift, n_occ in (("copy_aligned", 0, 1),
                                   ("copy_shift", 1, 1),
                                   ("copy_multi", 0, 3)):
            buf = base.clone()
            buf[at:at + plen] = phrase
            mask = torch.zeros(self.length, dtype=torch.bool)
            for occ in range(n_occ):
                o = dst + occ * 128 + shift
                buf[o:o + plen] = phrase
                mask[o:o + plen] = True
            self.items[name] = (buf[None].to(DEV), mask[None].to(DEV))

    def rotate(self, gen: torch.Generator | None = None) -> tuple:
        """Re-render the copy probes with a new source and destination.

        A *fixed* probe is memorised: 550 phase-2 steps on one 1 KB stream drove
        its span CE from 2.2 to 0.0004 nats.  That is harmless for a neutrality
        run (the val CE is measured on unseen docs, and an organ that only
        memorised the probe shows up as neutral in the leave-one-out), but it
        stops the aux from being a learning signal.  Rotate when the point is
        to teach a general far-copy skill.
        """
        gen = gen or torch.Generator().manual_seed(
            int(torch.randint(0, 2 ** 31 - 1, ()).item()))
        at = 32 + int(torch.randint(0, 192, (1,), generator=gen).item())
        dst = at + 448                     # leaves room for copy_multi (991)
        self._render(at, dst)
        return at, dst

    def get(self, key):
        return self.items[key]


def organ_probe_keys(organ: str):
    if organ == "moe":
        return ("text",)
    if organ == "index":
        return ("copy_aligned", "copy_shift")
    return ("copy_aligned",)


def probe_ce(model, probes: Probes, organ: str) -> float:
    """The organ's own objective at the current gate settings (no grad)."""
    vals = []
    with torch.no_grad():
        for key in organ_probe_keys(organ):
            ids, mask = probes.get(key)
            vals.append(float(masked_ce(model(ids, ids_cpu=ids.cpu()), ids, mask)))
    return float(np.mean(vals))


def probe_loss(model, probes: Probes, organ: str):
    """Differentiable form of ``probe_ce`` for the phase-1 aux term."""
    terms = []
    for key in organ_probe_keys(organ):
        ids, mask = probes.get(key)
        terms.append(masked_ce(model(ids, ids_cpu=ids.cpu()), ids, mask))
    return torch.stack(terms).mean()


def assembly_probe_loss(model, probes: Probes):
    """Assembly-level far-copy CE used as the phase-2 memory aux."""
    terms = []
    for key in ("copy_aligned", "copy_shift"):
        ids, mask = probes.get(key)
        terms.append(masked_ce(model(ids, ids_cpu=ids.cpu()), ids, mask))
    return torch.stack(terms).mean()


DIAG_VAL = {"moe"}          # organ whose diagnostic is val CE, not the probe
DIAG_CONSUMER = {"zp": ("bank",)}   # zp only acts through a memory consumer


def _diag_measure(model, probes, organ, va, val_docs):
    if organ in DIAG_VAL:
        return evaluate_val(model, va, val_docs)[0]
    return probe_ce(model, probes, organ)


def organ_diagnostic(model, probes, organ, gate_value, va=None,
                     val_docs: int = 8) -> dict:
    """Organ-isolated diagnostic: CE with every gate closed minus CE with only
    this organ open at ``gate_value``.  Positive delta = the organ helps.

    ``moe`` is scored on val CE (it is a capacity organ; the copy probe is not
    its job).  ``zp`` is scored with its consumer (the summary bank) open,
    because z_p is only ever read through another organ — with every consumer
    closed its diagnostic is structurally zero.

    All gates are saved and restored, so this is safe to call between training
    phases and leaves the model exactly as it found it.
    """
    saved = {n: model.gates.get_parameter(n).detach().clone()
             for n in model.gates.names}
    consumer = tuple(c for c in DIAG_CONSUMER.get(organ, ())
                     if c in model.gates.names)
    try:
        model.close_gates()
        for c in consumer:
            model.gates.set_value(c, gate_value)
        ce_off = _diag_measure(model, probes, organ, va, val_docs)
        model.gates.set_value(organ, gate_value)
        ce_on = _diag_measure(model, probes, organ, va, val_docs)
    finally:
        with torch.no_grad():
            for n, alpha in saved.items():
                model.gates.get_parameter(n).copy_(alpha)
    return {"ce_off": round(ce_off, 4), "ce_on": round(ce_on, 4),
            "delta": round(ce_off - ce_on, 4), "consumer": list(consumer),
            "kind": "val_ce" if organ in DIAG_VAL else "copy_span_ce"}


# ---------------------------------------------------------------------------
# phase 0 — identity audit
# ---------------------------------------------------------------------------

def phase0(model, teacher, tr, rng, probes, va, args) -> dict:
    t0 = time.time()
    # zero every organ's writing projection before anything is measured, so the
    # audit reports the graft the phases actually start from
    for organ in model.organ_names:
        emit({"phase": 0, "event": "graft_init", "organ": organ,
              "applied": graft_init(model, organ)})
    freeze_all(model)
    model.gates.close_all()
    model.eval()

    base_ce, _ = evaluate_val(teacher, va, args.val_docs)
    gated_ce, gated_docs = evaluate_val(model, va, args.val_docs)

    ids = torch.as_tensor(va[0][0])[None].to(DEV)
    with torch.no_grad():
        a = model(ids, ids_cpu=ids.cpu())
        b = teacher(ids, ids_cpu=ids.cpu())
    identity = float((a - b).abs().max())

    emit({"phase": 0, "event": "identity_audit",
          "base_ce": round(base_ce, 6), "gated_ce": round(gated_ce, 6),
          "base_ce_target": args.base_ce, "base_ce_tol": args.base_ce_tol,
          "identity_max_abs_diff": identity, "val_docs": args.val_docs,
          "gates": model.gates.values(),
          "organs": list(model.organ_names)})

    rows = []
    for organ in model.organ_names:
        model.gates.close_all()
        ces, diffs = [], []
        for _ in range(args.phase0_steps):
            ids = sample_text(tr, rng, args).to(DEV)
            with torch.no_grad():
                ce_m = float(full_ce(model(ids, ids_cpu=ids.cpu()), ids))
                ce_t = float(full_ce(teacher(ids, ids_cpu=ids.cpu()), ids))
            ces.append(ce_m)
            diffs.append(abs(ce_m - ce_t))
        # the damage the recipe is fixing: this organ at gate 1, random init
        model.gates.set_value(organ, args.phase1_gate)
        ce_open_init, _ = evaluate_val(model, va, args.val_docs)
        model.close_gates()
        row = {"phase": 0, "event": "organ_frozen_audit", "organ": organ,
               "steps": args.phase0_steps,
               "ce_mean": round(float(np.mean(ces)), 6),
               "ce_max_abs_diff_vs_base": max(diffs),
               "ce_open_init": round(ce_open_init, 6),
               "where": ORGAN_WHERE[organ]}
        emit(row)
        rows.append(row)

    passed = identity <= args.identity_atol
    base_ok = abs(gated_ce - args.base_ce) <= args.base_ce_tol
    repro_ok = abs(gated_ce - base_ce) <= 1e-3
    emit({"phase": 0, "event": "phase0_result",
          "identity_ok": passed, "base_ce_in_tolerance": base_ok,
          "reproduces_teacher": repro_ok,
          "seconds": round(time.time() - t0, 1)})

    assert passed, (f"identity at graft broken: max|logit diff|={identity:.3e} "
                    f"> {args.identity_atol}")
    assert repro_ok, (f"gated model does not reproduce the base CE: "
                      f"{gated_ce:.6f} vs {base_ce:.6f}")
    if not args.skip_base_assert:
        assert base_ok, (f"base CE {gated_ce:.4f} outside "
                         f"{args.base_ce} +/- {args.base_ce_tol}")
    return {"base_ce": base_ce, "gated_ce": gated_ce, "identity": identity,
            "organs": rows, "passed": passed and (base_ok or args.skip_base_assert)}


# ---------------------------------------------------------------------------
# phase 1 — per-organ alignment against the frozen base
# ---------------------------------------------------------------------------

def phase1(model, teacher, tr, rng, probes, va, args, p0) -> dict:
    results = {}
    init_damage = {r["organ"]: r["ce_open_init"] for r in p0["organs"]}
    for organ in model.organ_names:
        t0 = time.time()
        freeze_all(model)
        model.gates.close_all()
        model.gates.open_(organ, args.phase1_gate)   # pinned: a closed gate
        unfreeze_organ(model, organ, include_gate=False)  # cannot train the organ
        params = organ_parameters(model, organ)
        if not params:
            emit({"phase": 1, "event": "organ_aligned", "organ": organ,
                  "skipped": "no parameters"})
            continue
        opt = torch.optim.AdamW(params, lr=args.phase1_lr, weight_decay=0.01)
        model.train()
        kl_hist, own_hist = [], []
        diag0 = None
        diag_kw = dict(va=va, val_docs=args.val_docs)
        for step in range(args.phase1_steps):
            ids = sample_text(tr, rng, args).to(DEV)
            with torch.no_grad():
                base_lg = teacher(ids, ids_cpu=ids.cpu())
            with amp():
                lg = model(ids, ids_cpu=ids.cpu())
                kl = kl_to_base(lg, base_lg)
                own = (full_ce(lg, ids) if organ == "moe"
                       else probe_loss(model, probes, organ))
                loss = kl + args.aux_frac * own
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            kl_hist.append(float(kl))
            own_hist.append(float(own))
            if step == args.diag_burnin - 1:
                # the own objective has had `diag_burnin` steps to produce a
                # signal; D0 is what the KL must not destroy from here on
                diag0 = organ_diagnostic(model, probes, organ,
                                         args.phase1_gate, **diag_kw)

        diag1 = organ_diagnostic(model, probes, organ, args.phase1_gate, **diag_kw)
        ce_open, _ = evaluate_val(model, va, args.val_docs)
        model.close_gates()

        neutral = ce_open <= args.neutral_ce
        if diag0 is not None and diag0["delta"] > 1e-4:
            retention = diag1["delta"] / diag0["delta"]
            basis = "ratio"
            diag_ok = retention >= args.retention
        else:
            retention = None
            basis = "floor"          # nothing to retain; must at least not hurt
            diag_ok = diag1["delta"] >= -args.diag_tol

        row = {"phase": 1, "event": "organ_aligned", "organ": organ,
               "steps": args.phase1_steps, "gate": args.phase1_gate,
               "kl_first": round(kl_hist[0], 4), "kl_last": round(kl_hist[-1], 4),
               "own_first": round(own_hist[0], 4),
               "own_last": round(own_hist[-1], 4),
               "ce_open": round(ce_open, 4), "neutral_ce": args.neutral_ce,
               "neutral": bool(neutral),
               "ce_open_init": round(init_damage.get(organ, float("nan")), 4),
               "diag_burnin": diag0, "diag_final": diag1,
                "retention": None if retention is None else round(retention, 4),
               "retention_basis": basis, "retained": bool(diag_ok),
               "diag_tol": args.diag_tol,
               "passed": bool(neutral and diag_ok),
               "seconds": round(time.time() - t0, 1)}
        emit(row)
        results[organ] = row
    model.close_gates()
    emit({"phase": 1, "event": "phase1_result",
          "neutral": [o for o, r in results.items() if r.get("neutral")],
          "retained": [o for o, r in results.items() if r.get("retained")],
          "passed": [o for o, r in results.items() if r.get("passed")]})
    return results


# ---------------------------------------------------------------------------
# phase 2 — joint training with ramped gates
# ---------------------------------------------------------------------------

def phase2(model, tr, rng, probes, va, args, base_ce: float) -> dict:
    t0 = time.time()
    for p in model.parameters():
        p.requires_grad_(True)
    organ_ids = organ_parameter_ids(model)
    gate_ids = {id(p) for p in model.gates.parameters()}
    base_p = [p for p in model.parameters() if id(p) not in organ_ids
              and id(p) not in gate_ids]
    organ_p = [p for p in model.parameters() if id(p) in organ_ids]
    gate_p = [p for p in model.gates.parameters()]
    opt = torch.optim.AdamW(
        [{"params": base_p, "lr": args.lr * args.base_lr_scale},
         {"params": organ_p, "lr": args.lr},
         {"params": gate_p, "lr": args.lr}],
        weight_decay=0.01)
    group_lrs = [g["lr"] for g in opt.param_groups]
    warmup = max(1, int(round(args.warmup_frac * args.phase2_steps)))

    emit({"phase": 2, "event": "joint_start",
          "params_base": len(base_p), "params_organ": len(organ_p),
          "params_gate": len(gate_p), "warmup_steps": warmup,
          "ramp_steps": args.ramp_steps, "lr": args.lr,
          "base_lr_scale": args.base_lr_scale,
          "aux_weight": args.aux_weight, "repeat_frac": args.repeat_frac,
          "gates": model.gates.values()})

    model.gates.close_all()
    model.train()
    mem_organs = [o for o in model.organ_names if o != "moe"]
    for step in range(args.phase2_steps):
        ramp = min(1.0, (step + 1) / max(1, args.ramp_steps))
        if ramp < 1.0:
            for organ in model.organ_names:
                model.gates.set_value(organ, ramp)   # schedule wins during ramp
        if args.probe_rotate and step > 0 and step % args.probe_rotate == 0:
            probes.rotate()
        scale = min(1.0, (step + 1) / warmup)
        for group, base_lr in zip(opt.param_groups, group_lrs):
            group["lr"] = base_lr * scale

        ids = sample_text(tr, rng, args)
        mask = None
        if args.repeat_frac > 0:
            ids, mask = plant_repeats_tracked(ids, rng, args.repeat_frac)
            mask = mask.to(DEV)
        ids = ids.to(DEV)

        with amp():
            lg = model(ids, ids_cpu=ids.cpu())
            main = full_ce(lg, ids)
            total = main
            aux_mem = 0.0
            aux_moe = 0.0
            aux_src = None
            gates = model.gates.values()
            if mem_organs and max(gates[o] for o in mem_organs) > 0.0:
                w = sum(gates[o] for o in mem_organs) / len(mem_organs)
                # with a repeat curriculum the batch's copied spans are the
                # organ objective, so no second forward is needed; on clean
                # text the fixed far-copy probe supplies it
                if mask is not None and bool(mask.any()):
                    term, aux_src = masked_ce(lg, ids, mask), "batch"
                else:
                    term, aux_src = assembly_probe_loss(model, probes), "probe"
                aux_mem = float(args.aux_weight * w * term)
                total = total + args.aux_weight * w * term
            if "moe" in gates:
                aux_moe = float(args.aux_weight * gates["moe"] * main)
                total = total + args.aux_weight * gates["moe"] * main
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0 or step == args.phase2_steps - 1:
            emit({"phase": 2, "event": "joint_step", "step": step,
                  "loss": round(float(main), 4), "aux_mem": round(aux_mem, 4),
                  "aux_src": aux_src,
                  "aux_moe": round(aux_moe, 4), "ramp": round(ramp, 3),
                  "lr_scale": round(scale, 3), "gates": gates})

    val_ce, _ = evaluate_val(model, va, args.val_docs)
    row = {"phase": 2, "event": "joint_done", "val_ce": round(val_ce, 4),
           "base_ce": round(base_ce, 4),
           "delta_vs_base": round(val_ce - base_ce, 4),
           "gates": model.gates.values(),
           "seconds": round(time.time() - t0, 1)}
    emit(row)
    return row


# ---------------------------------------------------------------------------
# phase 3 — leave-one-out
# ---------------------------------------------------------------------------

def phase3(model, va, args, p1, base_ce) -> dict:
    ce_all, _ = evaluate_val(model, va, args.val_docs)
    rows = []
    for organ in model.organ_names:
        alpha = model.gates.get_parameter(organ)
        saved = alpha.detach().clone()
        model.gates.set_value(organ, 0.0)
        ce_loo, _ = evaluate_val(model, va, args.val_docs)
        with torch.no_grad():
            alpha.copy_(saved)
        delta = ce_loo - ce_all
        neutral = bool(p1.get(organ, {}).get("passed", False))
        shipped = bool(neutral and delta >= -args.loo_tol)
        row = {"phase": 3, "event": "leave_one_out", "organ": organ,
               "gate": model.gates.scalar(organ),
               "ce_without": round(ce_loo, 4), "ce_all": round(ce_all, 4),
               "delta_without": round(delta, 4), "loo_tol": args.loo_tol,
               "phase1_neutral": neutral, "shipped": shipped}
        emit(row)
        rows.append(row)

    for row in rows:
        if not row["shipped"]:
            model.gates.set_value(row["organ"], 0.0)
    ce_ship, _ = evaluate_val(model, va, args.val_docs)
    out = {"phase": 3, "event": "selection",
           "shipped": [r["organ"] for r in rows if r["shipped"]],
           "dropped": [r["organ"] for r in rows if not r["shipped"]],
           "val_ce_all_organs": round(ce_all, 4),
           "val_ce_shipped": round(ce_ship, 4),
           "base_ce": round(base_ce, 4),
           "delta_all_vs_base": round(ce_all - base_ce, 4),
           "delta_shipped_vs_base": round(ce_ship - base_ce, 4)}
    emit(out)
    return {"rows": rows, "ce_all": ce_all, "ce_shipped": ce_ship, **out}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="LOOM v5 graft-then-align")
    ap.add_argument("--base-ckpt", default="/data/ornith-byte/loom2_base.pt")
    ap.add_argument("--arm", default="full", choices=sorted(ARMS.keys()))
    ap.add_argument("--organs", default=None,
                    help="comma list subset of " + ",".join(ORGAN_ORDER))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--train-data", default="/data/ornith-byte/targets/train-full")
    ap.add_argument("--val-data", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--stream", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val-docs", type=int, default=8)

    ap.add_argument("--base-ce", type=float, default=0.710,
                    help="published base val CE the identity audit asserts")
    ap.add_argument("--base-ce-tol", type=float, default=0.002)
    ap.add_argument("--identity-atol", type=float, default=1e-6)
    ap.add_argument("--skip-base-assert", action="store_true")

    ap.add_argument("--phase0-steps", type=int, default=20)
    ap.add_argument("--phase1-steps", type=int, default=130)
    ap.add_argument("--phase1-lr", type=float, default=3e-4)
    ap.add_argument("--phase1-gate", type=float, default=1.0)
    ap.add_argument("--aux-frac", type=float, default=0.3,
                    help="phase-1 weight on the organ's own objective (<=0.3)")
    ap.add_argument("--neutral-ce", type=float, default=0.715)
    ap.add_argument("--diag-burnin", type=int, default=20)
    ap.add_argument("--retention", type=float, default=0.5)
    ap.add_argument("--diag-tol", type=float, default=0.005,
                    help="fallback tolerance in nats when there is no D0 "
                         "signal to retain")

    ap.add_argument("--phase2-steps", type=int, default=550)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-lr-scale", type=float, default=0.2)
    ap.add_argument("--warmup-frac", type=float, default=0.045)
    ap.add_argument("--ramp-steps", type=int, default=120)
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--repeat-frac", type=float, default=0.0)
    ap.add_argument("--probe-rotate", type=int, default=0,
                    help="re-render the phase-2 far-copy probe every N steps "
                         "(0 = fixed probe, which the organs memorise)")
    ap.add_argument("--log-every", type=int, default=50)

    ap.add_argument("--loo-tol", type=float, default=0.002)
    ap.add_argument("--out", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--results", default="/data/ornith-byte/loom5_results.json")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def build_models(args):
    kw = dict(ARMS[args.arm])
    if args.organs:
        want = {o.strip() for o in args.organs.split(",") if o.strip()}
        unknown = want - set(ORGAN_ORDER)
        if unknown:
            raise SystemExit(f"unknown organs {sorted(unknown)}")
        if "bank" not in want:
            kw["exact_every"] = 0
        if "index" not in want:
            kw["use_index"] = False
        if "slow" not in want:
            kw["levels"] = 0
        if "moe" not in want:
            kw["moe"] = False
        if "zp" not in want:
            kw["zp"] = False

    model = Loom5(d=args.d, layers=args.layers, **kw).to(DEV)
    teacher = Loom4(d=args.d, layers=args.layers, levels=0, gdn2=False,
                    use_index=False, exact_every=0, moe=False, zp=False).to(DEV)

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    load_base_weights(model, sd)
    load_base_weights(teacher, sd)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return model, teacher, kw


def main():
    global DEV
    args = parse_args()
    if args.smoke:
        args.phase0_steps, args.phase1_steps, args.diag_burnin = 2, 8, 3
        args.phase2_steps, args.ramp_steps, args.val_docs = 12, 6, 2
        args.log_every, args.skip_base_assert = 4, True
    if args.diag_burnin >= args.phase1_steps:
        args.diag_burnin = max(1, args.phase1_steps // 2)
        print(f"[v5] diag-burnin clamped to {args.diag_burnin} "
              f"(must be < phase1-steps)", flush=True)
    DEV = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    tr = TargetDataset(args.train_data, seq_len=args.stream)
    va = TargetDataset(args.val_data, seq_len=1024)
    model, teacher, kw = build_models(args)
    probes = Probes(va)

    emit({"phase": "start", "config": {k: v for k, v in vars(args).items()
                                       if k not in ("out", "results")},
          "arm_kw": kw, "organs": list(model.organ_names),
          "params_total": sum(p.numel() for p in model.parameters()),
          "params_base": sum(p.numel() for p in base_parameters(model)),
          "params_organ": sum(p.numel() for o in model.organ_names
                              for p in organ_parameters(model, o)),
          "gate_where": {o: ORGAN_WHERE[o] for o in model.organ_names},
          "device": DEV, "torch": torch.__version__})

    t0 = time.time()
    p0 = phase0(model, teacher, tr, rng, probes, va, args)
    p1 = phase1(model, teacher, tr, rng, probes, va, args, p0)
    p2 = phase2(model, tr, rng, probes, va, args, p0["base_ce"])
    p3 = phase3(model, va, args, p1, p0["base_ce"])

    summary = {"phase": "summary",
               "base_ce": round(p0["base_ce"], 4),
               "val_ce_after_joint": round(p2["val_ce"], 4),
               "val_ce_shipped": round(p3["val_ce_shipped"], 4),
               "delta_shipped_vs_base": round(p3["val_ce_shipped"] - p0["base_ce"], 4),
               "shipped": p3["shipped"], "dropped": p3["dropped"],
               "organs": list(model.organ_names),
               "gates": model.gates.values(),
               "seconds": round(time.time() - t0, 1)}
    emit(summary)

    torch.save({"model": model.state_dict(), "arm": args.arm, "arm_kw": kw,
                "organs": list(model.organ_names),
                "shipped": p3["shipped"], "gates": model.gates.values(),
                "base_ce": p0["base_ce"], "val_ce": p3["val_ce_shipped"],
                "args": {k: v for k, v in vars(args).items()}},
               args.out)
    if args.results:
        with open(args.results, "w") as fh:
            json.dump({"events": LOG, "summary": summary}, fh, indent=1)
    emit({"phase": "saved", "checkpoint": args.out, "results": args.results})


if __name__ == "__main__":
    main()
