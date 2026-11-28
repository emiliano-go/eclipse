"""Base-only control for graft-then-align: the same continued-training budget with no organs.

The control the graft experiment needs is NOT a from-scratch model.  It is the
SAME trained base checkpoint (``/data/ornith-byte/loom2_base.pt``, val CE
0.7119 on 8 val docs, tail 1024) continued for the SAME 550 steps at the SAME
learning rate the graft procedure's Phase 2 used for its base parameters, with
every organ absent.

What Phase 2 of ``runv5.py`` actually does to the base parameters
---------------------------------------------------------------
``phase2()`` builds AdamW over three parameter groups
(``runv5.py:471-476``)::

    [{"params": base_p,   "lr": args.lr * args.base_lr_scale},   # 3e-4 * 0.2 = 6e-5
     {"params": organ_p,  "lr": args.lr},                        # 3e-4  (absent here)
     {"params": gate_p,   "lr": args.lr}]                        # 3e-4  (absent here)

with ``weight_decay=0.01``, a linear warmup ``scale = min(1, (step+1)/warmup)``
where ``warmup = round(args.warmup_frac * steps)`` = ``round(0.045 * 550)`` =
25 steps, gradient clipping at 1.0, bf16 autocast, batch 8 x 1024-byte streams,
and the plain full-stream CE (``--repeat-frac 0.0`` by default, so no repeat
curriculum).  The organ aux terms contributed ``aux_weight * gate * term`` to
the loss; with no organs there are no such terms, which is exactly the
difference this control measures.

So the control is: 550 steps, AdamW(lr 6e-5 constant after a 25-step linear
warmup, wd 0.01), clip 1.0, bf16, batch 8 x 1024, plain CE, no curriculum,
no organs, evaluated with the 0.7119 protocol.

The question it answers
-----------------------
Grafted model reaches 0.5607 from a base of 0.7119 (delta -0.1512).  If this
control lands near 0.5607, the organs contributed ~nothing beyond continued
training; if it stays near 0.7119, the organs carry the whole gap.  The
report JSON prints both shares so the answer is one number, not an argument.

Usage
-----
    /data/ornith-byte/venv/bin/python loom/base_control.py
    /data/ornith-byte/venv/bin/python loom/base_control.py --seeds 0,1,2
    /data/ornith-byte/venv/bin/python loom/base_control.py --smoke    # ~1 min

Every run emits one JSON line per log interval and a final ``base_control``
JSON object; ``--results`` also writes the whole event log.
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

for _p in ("/home/eclipse/Documents/GitHub/eclipse/src",
           os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from byte_agent.shards import TargetDataset          # noqa: E402
from runv2 import forward_ce                         # noqa: E402
from v4 import Loom4                                 # noqa: E402

BASE_KW = dict(levels=0, gdn2=False, use_index=False, exact_every=0,
               moe=False, zp=False)

# the numbers this control is compared against (published, runv5_full)
BASE_CE = 0.7119        # loom2_base.pt on 8 val docs, tail 1024
GRAFT_CE = 0.5607       # same base after 550 joint steps with 5 organs

DEV = "cuda"
LOG: list[dict] = []


def emit(event: dict) -> None:
    LOG.append(event)
    print(json.dumps(event), flush=True)


def amp():
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if DEV.startswith("cuda") else nullcontext())


def full_ce(logits, ids):
    """The Phase-2 training loss, verbatim from ``runv5.full_ce``."""
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
        ids[:, 1:].reshape(-1))


def evaluate_val(model, va, ndocs: int = 8, tail: int = 1024):
    """The 0.7119 protocol: ``runv2.forward_ce`` on each of the first 8 docs."""
    was_training = model.training
    model.eval()
    per_doc = []
    with torch.no_grad():
        for i in range(min(ndocs, len(va))):
            ids = torch.as_tensor(va[i][0])[None].to(DEV)
            ce, _ = forward_ce(model, ids, tail=tail)
            per_doc.append(ce)
    if was_training:
        model.train()
    return float(np.mean(per_doc)), per_doc


def sample_text(tr, rng, batch: int, stream: int):
    """``runv5.sample_text``: batch random docs, first ``stream`` bytes each."""
    docs = rng.integers(0, len(tr), batch)
    return torch.stack([torch.as_tensor(tr[int(i)][0])[:stream] for i in docs])


def build_model(ckpt: str):
    model = Loom4(d=128, layers=8, **BASE_KW).to(DEV)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=True)
    return model, sd


def lr_at(step: int, base_lr: float, warmup: int) -> float:
    """Phase-2 warmup: linear from lr/warmup at step 0 to full lr at ``warmup``."""
    return base_lr * min(1.0, (step + 1) / warmup)


def train_one(model, tr, rng, args, base_lr: float, warmup: int) -> dict:
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            weight_decay=args.weight_decay)
    model.train()
    t0 = time.time()
    losses = []
    for step in range(args.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, base_lr, warmup)

        ids = sample_text(tr, rng, args.batch, args.stream).to(DEV)
        with amp():
            lg = model(ids, ids_cpu=ids.cpu())
            loss = full_ce(lg, ids)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))

        if step % args.log_every == 0 or step == args.steps - 1:
            done = step + 1
            el = time.time() - t0
            eta = el / done * (args.steps - done)
            emit({"event": "step", "step": step, "loss": round(losses[-1], 4),
                  "loss_ema": round(float(np.mean(losses[-50:])), 4),
                  "lr": opt.param_groups[0]["lr"],
                  "elapsed_s": round(el, 1), "eta_s": round(eta, 1)})

    return {"steps": args.steps, "lr": base_lr, "warmup_steps": warmup,
            "loss_first": round(losses[0], 4),
            "loss_last": round(float(np.mean(losses[-20:])), 4),
            "train_seconds": round(time.time() - t0, 1),
            "ms_per_step": round((time.time() - t0) * 1000 / args.steps, 1)}


def parse_args():
    ap = argparse.ArgumentParser(description="base-only control (no organs)")
    ap.add_argument("--base-ckpt", default="/data/ornith-byte/loom2_base.pt")
    ap.add_argument("--train-data", default="/data/ornith-byte/targets/train-full")
    ap.add_argument("--val-data", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0",
                    help="comma list of data-order seeds; the control is one "
                         "run of Phase 2, so seed 0 is the default")
    ap.add_argument("--steps", type=int, default=550,
                    help="runv5 --phase2-steps")
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="runv5 --lr (the graft's global LR)")
    ap.add_argument("--base-lr-scale", type=float, default=0.2,
                    help="runv5 --base-lr-scale: base params train at lr*scale")
    ap.add_argument("--warmup-frac", type=float, default=0.045,
                    help="runv5 --warmup-frac (0.045 * 550 = 25 warmup steps)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--stream", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val-docs", type=int, default=8)
    ap.add_argument("--val-tail", type=int, default=1024)
    ap.add_argument("--base-ce", type=float, default=BASE_CE)
    ap.add_argument("--base-ce-tol", type=float, default=0.002)
    ap.add_argument("--graft-ce", type=float, default=GRAFT_CE,
                    help="published grafted val CE the control is compared to")
    ap.add_argument("--skip-base-assert", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out", default="",
                    help="optional checkpoint path for the trained model")
    ap.add_argument("--results", default="",
                    help="optional path for the full JSON event log")
    ap.add_argument("--smoke", action="store_true",
                    help="30 steps, 2 val docs: plumbing check, not a result")
    return ap.parse_args()


def main():
    global DEV
    args = parse_args()
    if args.smoke:
        args.steps, args.val_docs = 30, 2
        args.log_every, args.skip_base_assert = 10, True
    DEV = args.device
    base_lr = args.lr * args.base_lr_scale
    warmup = max(1, int(round(args.warmup_frac * args.steps)))
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    tr = TargetDataset(args.train_data, seq_len=args.stream)
    va = TargetDataset(args.val_data, seq_len=1024)

    emit({"event": "start", "device": DEV, "torch": torch.__version__,
          "cuda": torch.cuda.is_available(),
          "base_ckpt": args.base_ckpt,
          "config": {"steps": args.steps, "lr": args.lr,
                     "base_lr_scale": args.base_lr_scale,
                     "base_lr": base_lr, "warmup_steps": warmup,
                     "weight_decay": args.weight_decay, "clip": args.clip,
                     "stream": args.stream, "batch": args.batch,
                     "val_docs": args.val_docs, "val_tail": args.val_tail,
                     "curriculum": "none (runv5 --repeat-frac 0)",
                     "organs": "none", "seeds": seeds},
          "train_docs": len(tr), "val_docs_available": len(va)})

    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model, sd = build_model(args.base_ckpt)

        ce0, docs0 = evaluate_val(model, va, args.val_docs, args.val_tail)
        emit({"event": "loaded", "seed": seed, "state_dict_keys": len(sd),
              "params": sum(p.numel() for p in model.parameters()),
              "val_ce_before": round(ce0, 4), "per_doc_before":
              [round(c, 4) for c in docs0]})
        # the control is only meaningful if it starts from the published base
        if not args.skip_base_assert:
            assert abs(ce0 - args.base_ce) <= args.base_ce_tol, (
                f"loaded base measures {ce0:.4f}, expected "
                f"{args.base_ce}+/-{args.base_ce_tol}; wrong checkpoint or "
                f"wrong eval protocol")

        tr_stats = train_one(model, tr, rng, args, base_lr, warmup)

        ce1, docs1 = evaluate_val(model, va, args.val_docs, args.val_tail)
        run = {"event": "run", "seed": seed,
               "val_ce_before": round(ce0, 4),
               "val_ce_after": round(ce1, 4),
               "delta_vs_base": round(ce1 - ce0, 4),
               "delta_vs_published_base": round(ce1 - args.base_ce, 4),
               "per_doc_after": [round(c, 4) for c in docs1],
               "train": tr_stats}
        emit(run)
        runs.append(run)

        if args.out:
            path = args.out if len(seeds) == 1 else \
                f"{os.path.splitext(args.out)[0]}_seed{seed}.pt"
            torch.save({"model": model.state_dict(), "kw": BASE_KW,
                        "seed": seed, "val_ce": ce1,
                        "args": {k: v for k, v in vars(args).items()}}, path)
            emit({"event": "saved", "checkpoint": path})

    # ---- the answer -------------------------------------------------------
    ces = [r["val_ce_after"] for r in runs]
    control = float(np.mean(ces))
    gap_total = args.base_ce - args.graft_ce          # 0.1512 with published numbers
    gap_training = args.base_ce - control             # what continued training bought
    gap_organs = control - args.graft_ce              # what the organs bought
    summary = {
        "event": "base_control",
        "control": "base checkpoint, no organs, 550 steps, base-param LR",
        "val_ce": round(control, 4),
        "val_ce_per_seed": [round(c, 4) for c in ces],
        "seeds": seeds,
        "base_ce": args.base_ce,
        "graft_ce": args.graft_ce,
        "gap_base_to_graft": round(gap_total, 4),
        "gap_explained_by_training": round(gap_training, 4),
        "gap_left_for_organs": round(gap_organs, 4),
        "training_share_of_gap": round(gap_training / gap_total, 3),
        "organ_share_of_gap": round(gap_organs / gap_total, 3),
        "verdict": ("organs contributed ~nothing beyond continued training"
                    if abs(control - args.graft_ce) < 0.02 else
                    "organs contributed the gap"
                    if abs(control - args.base_ce) < 0.02 else
                    "organs contributed part of the gap"),
        "budget": {"steps": args.steps, "base_lr": base_lr,
                   "warmup_steps": warmup,
                   "train_seconds": round(sum(r["train"]["train_seconds"]
                                              for r in runs), 1),
                   "ms_per_step": round(float(np.mean(
                       [r["train"]["ms_per_step"] for r in runs])), 1)},
        "caveat": ("one Phase-2 run at one data order; if the control lands "
                   "between, rerun with --seeds 0,1,2 for the spread"),
    }
    emit(summary)

    if args.results:
        with open(args.results, "w") as fh:
            json.dump({"events": LOG, "summary": summary}, fh, indent=1)
        emit({"event": "results", "path": args.results})


if __name__ == "__main__":
    main()
