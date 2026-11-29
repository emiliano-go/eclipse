"""loomloop - the ACTUAL LOOM decode loop: fixed state, O(1) per byte.

Every piece of state is bounded, so per-byte cost is CONSTANT regardless
of context length - the anti-transformer curve. Semantics mirror
v6.forward + copyfix2: per-byte attention (sinks + 128-window + self),
tile-aligned organs (z/bank/slow at 64B boundaries), ByteIndex stores
delayed by 8 positions (own key never serves own retrieve; distance >= 8
repeats hit, matching copyfix2's sub-chunk ordering).

Verification: loop logits == full-forward logits on a 512B prefix (same
math, same order) to <1e-3. Then: generate, then the flat-cost benchmark
(ms/byte at context 512 / 2048 / 8192 - the thesis chart).
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from copyfix2 import ByteIndex  # noqa: E402

dev = "cuda"
BANK_CAP = 64  # last-64 tile summaries (training saw <=16/1024B; flat cost)


class LoomLoop:
    def __init__(self, model, bank_cap=BANK_CAP):
        self.m = model.eval()
        self.d = model.d
        self.layers = len(model.blocks)
        self.bank_cap = bank_cap
        self.reset()

    def reset(self):
        m = self.m
        self.wbufs = [(None, None)] * self.layers   # last 128 of COMPLETED tiles
        self.curkv = [(None, None)] * self.layers   # current tile's k/v so far
        self.mems = m.slow.fresh_mems(1, dev, m.emb.weight.dtype) if m.slow else None
        self.read_vec = torch.zeros(1, self.d, device=dev)
        self.bank = None
        self.tile_idx = 0
        self.t = 0
        self.hs_sums = torch.zeros(self.layers, self.d, device=dev)
        self.tile_n = 0
        self.bidx = ByteIndex(table_bits=16, device=dev)
        self.ids = []
        g = ({n: m.gates.value(n) for n in m.gates.names}
             if hasattr(m, "gates") else {})
        self.g = g

    def pack_key(self, t):
        if t < 7:
            return None
        k = 0
        # pack_keys folds NEWEST byte first (ids[t] enters first, is most
        # significant); iterate the window in reverse.
        for b in reversed(self.ids[t - 7:t + 1]):
            k = (k * 261 + (b + 1)) & 0xFFFFFFFFFFFFFFFF  # int64 wrap
        return k - 2**64 if k >= 2**63 else k

    @torch.no_grad()
    def step(self, byte_id, copy_on=True):
        """Consume one byte at position t; return mixed log-probs (260,)
        for the byte at t+1. copy_on=False disables the copy gate AND its
        stores — the pure base path for verification."""
        m = self.m
        t = self.t
        # the current byte must be IN self.ids before any key is computed:
        # pack_key(t) uses ids[t-7..t], and a 7-element slice builds a
        # 7-byte key that can never fingerprint-match (the copy gate then
        # silently never fires).
        self.ids.append(byte_id)
        key_t = None
        if copy_on:
            if t >= 15:  # delayed store: key[t-8] (positions >= 7 only)
                ks = self.pack_key(t - 8)
                if ks is not None:
                    self.bidx.store(torch.tensor([ks], device=dev),
                                    torch.tensor([self.ids[t - 7]], device=dev))
            key_t = self.pack_key(t)
        nb, hit = (self.bidx.retrieve(torch.tensor([key_t], device=dev))
                   if key_t is not None else
                   (torch.zeros(1, dtype=torch.long, device=dev),
                    torch.zeros(1, 1, device=dev)))

        x = m.emb(torch.tensor([[byte_id]], device=dev))
        if m.slow is not None:
            x = x + self.read_vec
        pos = torch.tensor([t], device=dev)
        zero = torch.tensor(0.0, device=dev)
        newkv = []
        # v6 semantics: a byte sees wbuf(128, completed tiles) + the current
        # tile's bytes so far + itself — up to 192 keys, matching the full
        # forward's (wk_buf + current tile k) concatenation.
        for li, blk in enumerate(m.blocks):
            wk = self.wbufs[li][0]
            wv = self.wbufs[li][1]
            if self.curkv[li][0] is not None:
                wk = torch.cat([wk, self.curkv[li][0]], dim=2) if wk is not None else self.curkv[li][0]
                wv = torch.cat([wv, self.curkv[li][1]], dim=2) if wv is not None else self.curkv[li][1]
            x, k, v = blk(x, pos, wk, wv,
                          bank=self.bank, pool=m.pool, layer=li,
                          g_bank=self.g.get("bank", zero),
                          g_moe=self.g.get("moe", zero))
            self.hs_sums[li] += x[0, 0].float()
            ck, cv = self.curkv[li]
            ck = k if ck is None else torch.cat([ck, k], dim=2)
            cv = v if cv is None else torch.cat([cv, v], dim=2)
            self.curkv[li] = (ck, cv)

        self.t += 1
        self.tile_n += 1
        if self.tile_n == m.tile:
            self._tile_boundary()

        logits = F.linear(m.norm(x), m.emb.weight)[0, 0]
        base_lp = F.log_softmax(logits.float(), -1)
        if copy_on and float(hit[0, 0]) > 0:
            nb_emb = m.emb(nb)[0]
            g = m.copy_gate(base_lp[None], nb_emb[None], hit)[0, 0]
            lp = base_lp + torch.log1p(-g)
            lp[int(nb[0])] = torch.logaddexp(lp[int(nb[0])],
                                            torch.log(g + 1e-45))
        else:
            lp = base_lp
        return lp

    def _tile_boundary(self):
        m = self.m
        self.tile_n = 0
        if m.zp_w is not None:
            w = torch.softmax(m.zp_w, dim=0)
            z = sum(w[l] * self.hs_sums[l] / m.tile
                    for l in range(self.layers))
        else:
            z = self.hs_sums.sum(0) / (self.layers * m.tile)
        z = torch.tanh(z)[None]
        self.hs_sums = torch.zeros(self.layers, self.d, device=dev)
        self.bank = z[:, None, :] if self.bank is None else torch.cat(
            [self.bank, z[:, None, :]], dim=1)
        if self.bank.shape[1] > self.bank_cap:
            self.bank = self.bank[:, -self.bank_cap:]
        for li in range(self.layers):
            ck, cv = self.curkv[li]
            if ck is not None:
                wk, wv = self.wbufs[li]
                wk = ck if wk is None else torch.cat([wk, ck], dim=2)
                wv = cv if wv is None else torch.cat([wv, cv], dim=2)
                if wk.shape[2] > 128:
                    wk, wv = wk[:, :, -128:], wv[:, :, -128:]
                self.wbufs[li] = (wk, wv)
            self.curkv[li] = (None, None)
        if m.slow is not None:
            self.read_vec = m.slow.step(z, self.mems, self.tile_idx)
        self.tile_idx += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--gen_len", type=int, default=128)
    ap.add_argument("--contexts", default="512,2048,8192")
    ap.add_argument("--topk", type=int, default=0)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev)
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    model.eval()

    # ---- 1. verification: loop base logits == full forward ----
    ids = torch.as_tensor(va[0][0])[:512]
    loop2 = LoomLoop(model)
    lp_base = None
    for b in ids.tolist():
        lp_base = loop2.step(b, copy_on=False)  # pure base path
    with torch.no_grad():
        lg, _ = model(ids[None].to(dev), ids_cpu=ids[None])
        ref = F.log_softmax(lg[0, -1].float(), -1)
    diff = (lp_base - ref).abs().max().item()
    print(json.dumps({"stage": "verify",
                      "max_logprob_diff_vs_full_forward": round(diff, 6),
                      "pass": bool(diff < 1e-3)}), flush=True)

    # ---- 2. writing test with the live loop ----
    loop3 = LoomLoop(model)
    prompt = torch.as_tensor(va[1][0])[:128].tolist()
    lp = None
    for b in prompt:
        lp = loop3.step(b)
    gen = []
    for _ in range(a.gen_len):
        if a.topk > 0:
            top = torch.topk(lp, a.topk)
            p = torch.softmax(top.values / 0.9, -1)
            nxt = int(top.indices[torch.multinomial(p, 1)])
        else:
            nxt = int(lp.argmax())
        gen.append(nxt)
        lp = loop3.step(nxt)

    def show(bs):
        return "".join(chr(c) if 32 <= c < 127 else f"[{c}]" for c in bs)

    print(json.dumps({"stage": "generated", "len": a.gen_len,
                      "text": show(gen)}), flush=True)

    # ---- 3. the thesis chart: ms/byte at growing context ----
    rows = []
    for ctx in [int(x) for x in a.contexts.split(",")]:
        lo = LoomLoop(model)
        stream = []
        doc = 0
        while len(stream) < ctx + 64:
            stream.extend(torch.as_tensor(va[doc % len(va)][0]).tolist())
            doc += 1
        for b in stream[:ctx]:
            lo.step(b)
        torch.cuda.synchronize()
        t0 = time.time()
        lp = lo.step(lo.ids[-1])
        for _ in range(64):
            nxt = int(lp.argmax())
            lp = lo.step(nxt)
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000 / 64
        rows.append({"context_bytes": ctx, "ms_per_byte": round(ms, 2)})
    ratio = (max(r["ms_per_byte"] for r in rows)
             / min(r["ms_per_byte"] for r in rows))
    print(json.dumps({"stage": "flat_cost", "rows": rows,
                      "cost_growth_ratio": round(ratio, 3),
                      "flat_pass": bool(ratio < 1.5)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
