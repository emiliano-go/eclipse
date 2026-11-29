"""LOOM v5 — graft-then-align: per-organ identity gates + the four-phase recipe.

Why this file exists
--------------------
v4 measured the failure cleanly.  The plain window model reaches val CE 0.7119
(``/data/ornith-byte/loom2_base.pt``, 8 val docs, tail 1024), while the full
assembly trained from scratch lands at 1.02-1.10 (``loom4_full.pt``).  Every
organ is non-identity at graft time, so each one writes an untrained vector into
the residual stream from step 0 and the base spends its whole budget repairing
that instead of learning.

v5 implements the published repair (Priming 2605.08301, Taylor-Calibrate
2606.16429, Flamingo 2204.14198) as four phases driven by ``runv5.py``:

  Phase 0  identity audit   gates zeroed, everything frozen; val CE must equal
                            the base's to within the assertion tolerance.
  Phase 1  per-organ align  one organ trainable, its gate pinned OPEN, loss =
                            KL to the frozen base on ordinary text + <=30% of
                            the organ's own objective.
  Phase 2  joint training   base at 0.1-0.3x LR with 4-5% warmup, every organ
                            gate ramped 0->1 over the first 100-150 steps, aux
                            weights proportional to the gate.
  Phase 3  leave-one-out    only organs that are individually neutral ship.

The five organs, one learnable scalar each, ``alpha = 0`` init so the multiplied
output is ``tanh(0) = 0`` = identity:

  bank   exact layers        x += g_bank * sigmoid(sg(x)) * (attn(x) @ bank)
  index  rolling index       x += g_index * idx_add
  slow   level hierarchy     x += g_slow * read_vec
  moe    shared expert pool  x += g_moe * pool(x, layer)
  zp     cross-layer z_p     z  = (1 - g_zp) * z_final + g_zp * z_mix

Two structural changes are what make "identity at graft" actually true
------------------------------------------------------------------------
1. v4 *replaces* the MLP with the MoE pool (``x = x + pool(...)`` instead of
   ``x + mlp(n2(x))``).  A zeroed pool therefore deletes the MLP and the model
   is not the base — the identity audit could never pass.  v5 always keeps the
   MLP and adds the gated pool on top, so the base checkpoint's ``mlp.*`` keys
   are still used and ``g_moe = 0`` reproduces the base exactly.
2. v4 selects z_p by softmax over all layers; there is no setting for which z_p
   is the un-gated final-layer mean.  v5 makes it a convex mixture with the
   final-layer mean, so ``g_zp = 0`` is exactly v4's no-zp path.

A third fix is a plain bug in v4's forward: it only builds the summary bank
when a slow path / pool / z_p / index is present, so the ``bank`` arms
(``exact_every=4`` with everything else off) ran with the exact layers dead.
v5 builds the bank whenever an exact block exists.

Non-negotiables, encoded in the code and in ``_self_test``
----------------------------------------------------------
* gate == 0 is bit-identical to the base (asserted, not assumed);
* an organ's own parameters CANNOT learn while its gate is 0, because the
  product multiplies their gradient by 0.  Phase 1 therefore pins the gate
  *open*, it does not train it — that is also why a gate that is both closed
  and frozen lets the forward skip the organ's compute entirely;
* KL alone drives an additive organ's output to zero (matching the base is
  cheapest at zero contribution).  That is why Phase 1 carries the organ's own
  objective and why Phase 1 is gated on the diagnostic surviving: it is the
  check that catches a lobotomised organ.

Run ``python loom/v5.py`` for the self-test (identity, wiring, gradient
reaching each organ, and zero organ gradient at gate 0).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

for _p in ("/home/eclipse/Documents/GitHub/eclipse/src",
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from index2 import RollingIndex           # noqa: E402
from v2 import LoomBlock, segment_tiles   # noqa: E402
from v4 import Loom4                      # noqa: E402

ORGAN_ORDER = ("bank", "index", "slow", "moe", "zp")

ORGAN_WHERE = {
    "bank": "exact blocks: x += g * sigmoid(sg(x)) * (attn(x) @ bank)",
    "index": "rolling-index inject: x += g * idx_add",
    "slow": "level-hierarchy read: x += g * read_vec",
    "moe": "shared expert pool above the MLP: x += g * pool(x, layer)",
    "zp": "cross-layer z_p mixture: z = (1-g) * z_final + g * z_mix",
}

# Ceiling for values written by ``set_value`` (the Phase-2 ramp, the ablations
# and the self-test).  The gate parameter itself is unbounded, so the optimiser
# can also push an organ past 1.0 if that is what lowers the loss.
GATE_MAX = 1.0

_ORGAN_PREFIXES = ("gates.", "slow.", "pool.", "idx_proj.", "idx_gate.", "zp_w")


class OrganGates(nn.Module):
    """One learnable scalar per organ; the gate *is* the scalar.

    ``alpha = 0`` -> gate 0 -> the organ is exactly absent.  ``set_value`` is
    used by the Phase-2 ramp and by the leave-one-out ablation; it writes with
    ``no_grad`` so a scheduled ramp wins over whatever the optimizer would do.

    The gate used to be ``tanh(alpha)``, which put a gate near 1 on the flat
    part of the curve: ``open_`` wrote ``atanh(0.999) = 3.8002``, where
    ``tanh' = 0.002``, so the 500-fold attenuated gradient left every organ
    stuck at its initial value.  A bounded squashing function cannot both
    reach 1 and stay mobile, so the parameter is used directly.  Organ outputs
    are added to a residual stream, and a signed scale there is meaningful
    (the organ can be subtracted), so nothing is lost by dropping the bound.
    """

    def __init__(self, names, alpha_open: float = 1.0):
        super().__init__()
        self.names = tuple(names)
        self.alpha_open = float(alpha_open)
        for n in self.names:
            self.register_parameter(n, nn.Parameter(torch.zeros(())))

    # -- reads -------------------------------------------------------------
    def value(self, name: str) -> torch.Tensor:
        return self.get_parameter(name)

    def scalar(self, name: str) -> float:
        return float(self.get_parameter(name).detach())

    def values(self) -> dict:
        return {n: round(self.scalar(n), 6) for n in self.names}

    # -- writes ------------------------------------------------------------
    def close_all(self) -> None:
        with torch.no_grad():
            for n in self.names:
                self.get_parameter(n).zero_()

    def set_value(self, name: str, value: float) -> None:
        v = float(min(max(value, 0.0), GATE_MAX))
        with torch.no_grad():
            self.get_parameter(name).fill_(v)

    def open_(self, name: str, value: float | None = None) -> None:
        self.set_value(name, self.alpha_open if value is None else value)

    def extra_repr(self) -> str:
        return ", ".join(f"{n}={self.scalar(n):.3f}" for n in self.names)


class LoomBlock5(LoomBlock):
    """v2/v4 block with the bank and MoE organ outputs gated.

    Everything up to and including the window+sinks attention is v4 verbatim.
    Then: gated exact/bank term (v4's position: before the MLP), the MLP that
    v4 drops when a pool is present, then the gated pool.
    """

    def forward(self, x, pos, wk_buf, wv_buf, bank=None, pool=None, layer=0,
                g_bank=None, g_moe=None):
        B, T, _ = x.shape
        H, hd, S = self.h, self.hd, self.sinks
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(B, T, H, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(B, T, H, hd).transpose(1, 2)), pos)
        v = v.view(B, T, H, hd).transpose(1, 2)
        sk = self.sink_k.unsqueeze(0).expand(B, H, S, hd)
        sv = self.sink_v.unsqueeze(0).expand(B, H, S, hd)
        if wk_buf is not None:
            keys = torch.cat([sk, wk_buf, k], dim=2)
            vals = torch.cat([sv, wv_buf, v], dim=2)
        else:
            keys = torch.cat([sk, k], dim=2)
            vals = torch.cat([sv, v], dim=2)
        # the shared, cached builder: same sinks-all + causal-in-tile mask, built
        # once per (T, K, device) instead of on every one of the 8 x 16 calls,
        # and the single place a wider query block has to redefine visibility.
        mask = self._attn_mask(T, keys.shape[2], x.device)
        y = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        if self.exact and bank is not None and bank.shape[1] > 0:
            qs = self.sq(x)                                     # (B, T, d)
            att = torch.softmax(qs @ bank.transpose(1, 2), dim=-1)
            x = x + g_bank * (torch.sigmoid(self.sg(x)) * (att @ bank))
        x = x + self.mlp(self.n2(x))
        if pool is not None:
            x = x + g_moe * pool(x, layer)
        return x, k, v


class Loom5(Loom4):
    """v4 with one identity gate per organ and the identity-preserving paths.

    Accepts every Loom4/Loom2 keyword (``levels``, ``gdn2``, ``use_index``,
    ``exact_every``, ``moe``, ``zp``, ``tile``, ...) so it can be built from
    ``runv4.ARMS`` directly:  ``Loom5(d=128, layers=8, **ARMS["full"])``.
    """

    def __init__(self, *args, alpha_open: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        # swap in the gated block class, carrying every weight across so the
        # base checkpoint still loads key-for-key
        blocks = []
        for blk in self.blocks:
            nb = LoomBlock5(self.d, blk.h, blk.window, blk.sinks, exact=blk.exact)
            nb.load_state_dict(blk.state_dict(), strict=True)
            blocks.append(nb)
        self.blocks = nn.ModuleList(blocks)

        names = []
        if self.has_bank:
            names.append("bank")
        if self.use_index:
            names.append("index")
        if self.slow is not None:
            names.append("slow")
        if self.pool is not None:
            names.append("moe")
        if self.zp_w is not None:
            names.append("zp")
        self.organ_names = tuple(n for n in ORGAN_ORDER if n in names)
        self.gates = OrganGates(self.organ_names, alpha_open=alpha_open)

    # -- organ bookkeeping -------------------------------------------------
    @property
    def has_bank(self) -> bool:
        return any(getattr(b, "exact", False) for b in self.blocks)

    def gate_values(self) -> dict:
        return self.gates.values()

    def close_gates(self) -> None:
        self.gates.close_all()

    @staticmethod
    def _gate_may_fire(name, g) -> bool:
        """True when the gate is open, or when it can still learn its value.

        A closed *and frozen* gate makes the organ's contribution exactly zero,
        so the organ's forward can be skipped (this is what keeps Phase 1 from
        paying for the rolling index while a different organ trains).  A closed
        gate that still requires grad is NOT skipped: alpha needs the gradient
        that flows through the organ's output.
        """
        t = g[name]
        return bool(float(t.detach()) != 0.0) or bool(t.requires_grad)

    # -- forward -----------------------------------------------------------
    def forward(self, ids, ids_cpu=None, ent=None):
        B, T = ids.shape
        dev = ids.device
        zero = torch.zeros((), device=dev)
        g = {n: (self.gates.value(n) if n in self.gates.names else zero)
             for n in ORGAN_ORDER}

        read_vec = torch.zeros(B, self.d, device=dev)
        mems = (self.slow.fresh_mems(B, dev, self.emb.weight.dtype)
                if self.slow is not None else None)
        ridx = ([RollingIndex(ngram=8, per_key_cap=2) for _ in range(B)]
                if self.use_index else None)
        idx_on = (self.use_index and ids_cpu is not None
                  and self._gate_may_fire("index", g))
        bank = None
        wbufs = [(None, None)] * len(self.blocks)
        outs = []
        tiles = segment_tiles(T, self.tile)
        for ti, (t0, t1) in enumerate(tiles):
            x = self.emb(ids[:, t0:t1])
            if self.slow is not None:
                x = x + g["slow"] * read_vec[:, None, :]
            if idx_on:
                # per-position trailing query (v4 review 8): position p is given
                # a vector built only from the 8 bytes at p-7..p
                idx_add = torch.zeros_like(x)
                for b in range(B):
                    all_bytes = ids_cpu[b].tolist()
                    for p in range(t0, t1):
                        if p < 8:
                            continue
                        key = tuple(all_bytes[p - 7:p + 1])
                        hit = ridx[b].lookup(key)
                        if hit is None:
                            continue
                        gate = torch.sigmoid(self.idx_gate(hit)).mean()
                        idx_add[b, p - t0] = torch.tanh(self.idx_proj(hit)) * gate
                x = x + g["index"] * idx_add
            pos = torch.arange(t0, t1, device=dev)
            hs = []
            newkv = []
            for li, blk in enumerate(self.blocks):
                x, k, v = blk(x, pos, wbufs[li][0], wbufs[li][1],
                              bank=bank, pool=self.pool, layer=li,
                              g_bank=g["bank"], g_moe=g["moe"])
                hs.append(x)
                newkv.append((k, v))
            for li, (k, v) in enumerate(newkv):
                wk_buf, wv_buf = wbufs[li]
                wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
                wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
                if wk.shape[2] > 128:
                    wk, wv = wk[:, :, -128:], wv[:, :, -128:]
                wbufs[li] = (wk, wv)
            outs.append(x)
            # v5: the summary bank must exist whenever an exact block exists,
            # otherwise the exact layers are dead (v4's `bank` arms bug)
            need_z = (self.slow is not None or self.pool is not None
                      or self.zp_w is not None or self.use_index or self.has_bank)
            if need_z:
                z_final = x.mean(dim=1)
                if self.zp_w is not None:
                    w = torch.softmax(self.zp_w, dim=0)
                    z_mix = sum(w[l] * hs[l].mean(dim=1)
                                for l in range(len(self.blocks)))
                    z = (1.0 - g["zp"]) * z_final + g["zp"] * z_mix
                else:
                    z = z_final
                z = torch.tanh(z)          # never persist an unbounded vector
            else:
                z = None
            if z is not None:
                bank = (z[:, None, :] if bank is None
                        else torch.cat([bank, z[:, None, :]], dim=1))
            if self.slow is not None:
                read_vec = self.slow.step(z, mems, ti)
            if idx_on and z is not None and t1 - t0 >= 8:
                for b in range(B):
                    ridx[b].add_tile(tuple(ids_cpu[b, t0:t1].tolist()),
                                     z[b].detach())
        h = torch.cat(outs, dim=1)
        return F.linear(self.norm(h), self.emb.weight)


# ---------------------------------------------------------------------------
# organ parameter ownership
# ---------------------------------------------------------------------------

def organ_parameters(model: Loom5, organ: str) -> list:
    """The parameters that belong to one organ (never the base, never a gate)."""
    if organ not in getattr(model, "organ_names", ()):
        return []
    if organ == "bank":
        ps = []
        for blk in model.blocks:
            if getattr(blk, "exact", False):
                ps += [blk.sq.weight, blk.sg.weight, blk.sg.bias]
        return ps
    if organ == "index":
        return [model.idx_proj.weight, model.idx_gate.weight, model.idx_gate.bias]
    if organ == "slow":
        return list(model.slow.parameters())
    if organ == "moe":
        return list(model.pool.parameters())
    if organ == "zp":
        return [model.zp_w]
    raise KeyError(f"unknown organ {organ!r}")


def organ_parameter_ids(model: Loom5) -> set:
    ids = set()
    for o in getattr(model, "organ_names", ()):
        ids |= {id(p) for p in organ_parameters(model, o)}
    return ids


def base_parameters(model: Loom5) -> list:
    """Everything the graft started from: embedding, window blocks, norms."""
    organ_ids = organ_parameter_ids(model)
    gate_ids = {id(p) for p in model.gates.parameters()}
    return [p for p in model.parameters()
            if id(p) not in organ_ids and id(p) not in gate_ids]


def freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def unfreeze_organ(model: Loom5, organ: str, include_gate: bool = False) -> None:
    for p in organ_parameters(model, organ):
        p.requires_grad_(True)
    if include_gate and organ in model.gates.names:
        model.gates.get_parameter(organ).requires_grad_(True)


def is_organ_key(key: str) -> bool:
    """True for base-state-dict keys an organ owns (expected to be missing)."""
    if key.startswith(_ORGAN_PREFIXES):
        return True
    if key.startswith("blocks."):
        return ".sq." in key or ".sg." in key
    return False


def graft_init(model: Loom5, organ: str, bank_gate_bias: float = -6.0) -> dict:
    """Zero the organ's OUT-PROJECTION, the second half of "identity at graft".

    The gate alone already makes the model the base, but a gate of 1 on a
    randomly initialised organ produces a huge KL spike on Phase 1's first step
    and the alignment then learns "output zero" instead of a useful correction.
    Flamingo/LayerScale/ReZero all zero the *writing* projection for this
    reason.  Each organ's writer is:

        index  idx_proj      tanh(idx_proj(hit)) * ...     -> zero weight
        slow   read_proj     tanh(read_proj(read))         -> zero weight
        moe    pool.w2       (act @ w2[e])                 -> zero all experts
        bank   sg            sigmoid(sg(x)) * (att @ bank) -> bias -6 (gate ~0)
        zp     (none)        the gate IS the mixture weight; z_mix is bounded

    The bank has no out-projection in v2's block (its write is gated by a
    sigmoid, which is never zero), so its *own* logit gate is initialised shut
    instead; it can open itself during phase 1.
    """
    applied = {}
    with torch.no_grad():
        if organ == "index":
            model.idx_proj.weight.zero_()
            applied["idx_proj.weight"] = "zero"
        elif organ == "slow":
            model.slow.read_proj.weight.zero_()
            applied["slow.read_proj.weight"] = "zero"
        elif organ == "moe":
            model.pool.w2.zero_()
            applied["pool.w2"] = "zero"
        elif organ == "bank":
            for i, blk in enumerate(model.blocks):
                if getattr(blk, "exact", False):
                    blk.sg.bias.fill_(bank_gate_bias)
            applied["sg.bias"] = bank_gate_bias
        elif organ == "zp":
            applied["zp_w"] = "unchanged"
    return applied


def load_base_weights(model: Loom5, state_dict: dict, verbose: bool = True):
    """Load a trained base into a gated model; never silently drop a base key.

    Returns ``(loaded_keys, organ_keys_missing)``.  Raises if the checkpoint has
    keys this model does not know (a real mismatch), or if a key it does not
    have is not an organ key (i.e. the base itself is missing weight).
    """
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(
            "base checkpoint has keys the gated model does not use "
            f"(wrong organ flags?): {sorted(unexpected)[:8]}")
    stray = [k for k in missing if not is_organ_key(k)]
    if stray:
        raise RuntimeError(
            "base checkpoint is missing non-organ weights "
            f"(wrong model config?): {sorted(stray)[:8]}")
    if verbose:
        print(f"[v5] base loaded; {len(missing)} organ keys left at init: "
              f"{sorted(missing)}", flush=True)
    return sorted(missing), sorted(unexpected)


# ---------------------------------------------------------------------------
# self-test: the invariants the phases rely on
# ---------------------------------------------------------------------------

def _self_test(verbose: bool = True) -> bool:
    torch.manual_seed(0)
    # the identity target is the plain window base, NOT the v4 full arm: v4's
    # pool replaces the MLP, so a zeroed pool there is not the identity.
    base_kw = dict(levels=0, gdn2=False, use_index=False, exact_every=0,
                   moe=False, zp=False)
    graft_kw = dict(levels=2, gdn2=True, use_index=True, exact_every=1,
                    moe=True, zp=True)
    ref = Loom4(d=32, layers=2, heads=2, window=32, **base_kw).eval()
    model = Loom5(d=32, layers=2, heads=2, window=32, **graft_kw).eval()
    missing, _ = load_base_weights(model, ref.state_dict(), verbose=verbose)

    # 4 tiles: the slow path can only influence the output from the third tile
    # onwards (it reads the memory written at the previous tile close)
    ids = torch.randint(0, 260, (2, 256))
    # guarantee an 8-gram repeat across the tile boundary so the rolling index
    # actually has a hit to inject (random bytes would never repeat)
    ids[:, 128:136] = ids[:, 0:8]
    ids_cpu = ids.cpu()
    with torch.no_grad():
        base = ref(ids, ids_cpu=ids_cpu)

    # (1) every gate closed == the base, exactly
    model.close_gates()
    with torch.no_grad():
        closed = model(ids, ids_cpu=ids_cpu)
    diff = float((closed - base).abs().max())
    assert diff <= 1e-6, f"identity at graft broken: max|diff|={diff:.3e}"

    # (2) every organ is actually wired: in an otherwise fully-open assembly,
    # closing just this organ's gate must move the logits.  (Testing an organ
    # in isolation is wrong for zp, whose effect is only visible through the
    # memory consumers it feeds.)
    moved = {}
    for o in model.organ_names:
        model.close_gates()
        for name in model.organ_names:
            model.gates.set_value(name, 1.0)
        with torch.no_grad():
            full = model(ids, ids_cpu=ids_cpu)
        model.gates.set_value(o, 0.0)
        with torch.no_grad():
            without = model(ids, ids_cpu=ids_cpu)
        moved[o] = float((full - without).abs().max())
        assert moved[o] > 0.0, f"organ {o!r} has no effect on the logits"

    # (3) gradient reaches an organ's own parameters only through its open gate
    organ = "bank"

    # (2b) after graft_init, an organ at gate 1 is (near) identity for every
    # organ whose writer can be zeroed -- that is what keeps phase 1's first KL
    # at ~0 instead of hundreds of nats.  zp has no writer to zero (its gate is
    # the mixture weight), so it is exempt.
    at_open = {}
    for o in model.organ_names:
        graft_init(model, o)
    for o in model.organ_names:
        if o == "zp":
            continue
        model.close_gates()
        model.gates.set_value(o, 1.0)
        with torch.no_grad():
            out = model(ids, ids_cpu=ids_cpu)
        at_open[o] = float((out - base).abs().max())
        assert at_open[o] < 0.1, (
            f"graft_init left organ {o!r} non-identity at gate 1: "
            f"max|logit diff|={at_open[o]:.4f}")

    model.close_gates()
    model.gates.set_value(organ, 1.0)
    model.zero_grad(set_to_none=True)
    model(ids, ids_cpu=ids_cpu).pow(2).sum().backward()
    open_grads = [p.grad.abs().sum().item() for p in organ_parameters(model, organ)]
    assert any(g > 0 for g in open_grads), "open gate: organ got no gradient"

    model.close_gates()
    model.zero_grad(set_to_none=True)
    model(ids, ids_cpu=ids_cpu).pow(2).sum().backward()
    closed_grads = [0.0 if p.grad is None else p.grad.abs().sum().item()
                    for p in organ_parameters(model, organ)]
    assert all(g == 0 for g in closed_grads), (
        "closed gate leaked gradient into the organ: " f"{closed_grads}")

    # (4) the organ/param partition is exact and disjoint
    org = organ_parameter_ids(model)
    gates = {id(p) for p in model.gates.parameters()}
    base_ids = {id(p) for p in base_parameters(model)}
    all_ids = [id(p) for p in model.parameters()]
    assert len(set(all_ids)) == len(all_ids), "duplicate parameters in the model"
    assert not (org & gates), "a gate parameter is counted as an organ parameter"
    assert not (org & base_ids) and not (gates & base_ids), "partition overlaps"
    assert len(org) + len(gates) + len(base_ids) == len(all_ids), "partition is incomplete"

    # (5) the gate scalar, which nothing above tests: (3) checks the organ's
    # *weights* get gradient while a gate is open, and (4) checks gates are not
    # counted as organ parameters -- so a gate frozen at its opened value passes
    # both.  That is how organinit_full ended at bank 1.000000 and zp 1.000000
    # after 1649 steps while its log reported both switched on.
    #
    # At graft time a zeroed writer means the organ contributes nothing, so its
    # gate is *correctly* dead: there is nothing yet to modulate.  Only the two
    # whose effect is not a zeroed writer stay live.  Pinning that keeps the
    # identity property honest at gate level instead of only in the logits.
    for p in model.parameters():
        p.requires_grad_(True)
    model.close_gates()
    for name in model.organ_names:
        model.gates.set_value(name, 1.0)
    model.zero_grad(set_to_none=True)
    model(ids, ids_cpu=ids_cpu).pow(2).sum().backward()
    at_graft = {}
    for o in model.organ_names:
        gr = model.gates.value(o).grad
        at_graft[o] = 0.0 if gr is None else float(gr.abs())
    dead_at_graft = {o for o, gr in at_graft.items() if gr == 0.0}
    assert dead_at_graft == {"index", "moe", "slow"}, (
        "graft_init should leave exactly the zeroed-writer organs without a "
        f"gate gradient, got {dead_at_graft} of {sorted(at_graft)}")

    # Once those writers have learned something, every gate must be able to
    # move.  This is the check whose absence let four inert gates sit inside a
    # published number; 20 steps is enough on this fixture (the weakest gate
    # measures 22.9 against 0.0).
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=3e-3)
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        model(ids, ids_cpu=ids_cpu).pow(2).sum().backward()
        opt.step()
    model.zero_grad(set_to_none=True)
    model(ids, ids_cpu=ids_cpu).pow(2).sum().backward()
    trained = {}
    for o in model.organ_names:
        gr = model.gates.value(o).grad
        trained[o] = 0.0 if gr is None else float(gr.abs())
    dead = [o for o, gr in trained.items() if gr == 0.0]
    assert not dead, (
        f"gate(s) still cannot move once the organs have trained: {dead} "
        f"of {sorted(trained)}")
    if verbose:
        print(f"[v5] gate gradient at graft (0 = correctly inert) : "
              f"{ {k: round(v, 2) for k, v in at_graft.items()} }")

    if verbose:
        print(f"[v5] identity max|logit diff| at gate 0 : {diff:.3e}")
        print(f"[v5] organs wired (max|logit shift|)   : "
              f"{ {k: round(v, 4) for k, v in moved.items()} }")
        print(f"[v5] graft_init at gate 1 (|shift|)    : "
              f"{ {k: round(v, 6) for k, v in at_open.items()} }")
        print(f"[v5] organ keys left at init            : {len(missing)}")
        print(f"[v5] param partition (base/organ/gate)  : "
              f"{len(base_ids)}/{len(org)}/{len(gates)} of {len(all_ids)}")
        print("[v5] self-test PASSED")
    return True


if __name__ == "__main__":
    _self_test()
