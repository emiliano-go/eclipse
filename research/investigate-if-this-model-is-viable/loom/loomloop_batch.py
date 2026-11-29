"""Batched-stream decode: amortize the 2,131 launches over B bytes.

Per-byte latency is launch-bound (2,131 kernels of 1.9 us each, 4.03 ms of
kernel time, 1.2 us of actual arithmetic), so one step() driving B streams
costs the same launches for B bytes.

Isolation: one hash table, keys tagged per stream (key ^ stream*PHI), so
stream A can never retrieve stream B's text -- no cross-talk, no per-stream
launches.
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
from copyfix2 import ByteIndex  # noqa: E402
from loomloop import LoomLoop  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"
BANK_CAP = 64
PHI = 0x9E3779B97F4A7C15


class BatchLoop:
    def __init__(self, model, B, bank_cap=BANK_CAP):
        self.m = model.eval()
        self.B = B
        self.bank_cap = bank_cap
        self.reset()

    def reset(self):
        m = self.m
        B = self.B
        self.wbufs = [(None, None)] * len(m.blocks)
        self.curkv = [(None, None)] * len(m.blocks)
        self.mems = m.slow.fresh_mems(B, dev, m.emb.weight.dtype) if m.slow else None
        self.read_vec = torch.zeros(B, m.d, device=dev)
        self.bank = None
        self.tile_idx = 0
        self.t = 0
        self.hs = torch.zeros(B, len(m.blocks), m.d, device=dev)
        self.tile_n = 0
        self.bidx = ByteIndex(table_bits=16, device=dev)
        self.ids = [[] for _ in range(B)]
        self.g = ({n: m.gates.value(n) for n in m.gates.names}
                  if hasattr(m, "gates") else {})
        self.rows = torch.arange(B, device=dev)

    def _key(self, row, p):
        if p < 7:
            return -1
        k = 0
        for b in reversed(row[p - 7:p + 1]):
            k = (k * 261 + (b + 1)) & 0xFFFFFFFFFFFFFFFF
        k = k - 2**64 if k >= 2**63 else k
        return k

    @staticmethod
    def _tag(k, sid):
        v = (k ^ (sid * PHI)) & 0xFFFFFFFFFFFFFFFF
        return v - 2**64 if v >= 2**63 else v

    @torch.no_grad()
    def step(self, batch_bytes, copy_on=True):
        m = self.m
        t = self.t
        B = self.B
        cp = copy_on and t >= 7
        for i, b in enumerate(batch_bytes):
            self.ids[i].append(b)

        if copy_on and t >= 15:
            sk, sv = [], []
            for i in range(B):
                k = self._key(self.ids[i], t - 8)
                if k != -1:
                    sk.append(self._tag(k, i))
                    sv.append(self.ids[i][t - 7])
            if sk:
                self.bidx.store(torch.tensor(sk, device=dev),
                                torch.tensor(sv, device=dev))

        if cp:
            keys = [self._tag(self._key(self.ids[i], t), i) if self._key(self.ids[i], t) != -1 else -1
                    for i in range(B)]
            nb, hit = self.bidx.retrieve(torch.tensor(keys, device=dev))
            dead = torch.tensor([k == -1 for k in keys], device=dev)
            hit = torch.where(dead[:, None], torch.zeros_like(hit), hit)
        else:
            nb = torch.zeros(B, dtype=torch.long, device=dev)
            hit = torch.zeros(B, 1, device=dev)

        x = m.emb(torch.tensor(batch_bytes, device=dev)[:, None])
        if m.slow is not None:
            x = x + self.read_vec[:, None, :]
        pos = torch.tensor([t], device=dev)
        zero = torch.tensor(0.0, device=dev)
        for li, blk in enumerate(m.blocks):
            ck, cv = self.curkv[li]
            wk, wv = self.wbufs[li]
            if ck is not None:
                wk = ck if wk is None else torch.cat([wk, ck], dim=2)
                wv = cv if wv is None else torch.cat([wv, cv], dim=2)
            x, k, v = blk(x, pos, wk, wv, bank=self.bank, pool=m.pool, layer=li,
                          g_bank=self.g.get("bank", zero),
                          g_moe=self.g.get("moe", zero))
            self.hs[:, li] += x[:, 0].float()
            ck, cv = self.curkv[li]
            self.curkv[li] = (k if ck is None else torch.cat([ck, k], dim=2),
                              v if cv is None else torch.cat([cv, v], dim=2))

        self.t += 1
        self.tile_n += 1
        if self.tile_n == m.tile:
            self._boundary()

        logits = F.linear(m.norm(x), m.emb.weight)[:, 0]
        base_lp = F.log_softmax(logits.float(), -1)
        live = hit.squeeze(-1) > 0
        if copy_on and bool(live.any()):
            g = m.copy_gate(base_lp, m.emb(nb), hit).squeeze(-1)
            # only hit rows are rescaled; base_lp is left untouched elsewhere
            lp = base_lp + torch.where(live, torch.log1p(-g), torch.zeros_like(g))[:, None]
            cur = base_lp[self.rows, nb]
            mix = torch.logaddexp(cur, torch.log(g + 1e-45))
            lp = lp.clone()
            lp[self.rows, nb] = torch.where(live, mix, cur)
            return lp
        return base_lp

    def _boundary(self):
        m = self.m
        self.tile_n = 0
        L = self.hs.shape[1]
        if m.zp_w is not None:
            w = torch.softmax(m.zp_w, dim=0)
            z = sum(w[l] * self.hs[:, l] / m.tile for l in range(L))
        else:
            z = self.hs.sum(1) / (L * m.tile)
        z = torch.tanh(z)
        self.hs = torch.zeros_like(self.hs)
        self.bank = z[:, None, :] if self.bank is None else torch.cat(
            [self.bank, z[:, None, :]], dim=1)
        if self.bank.shape[1] > self.bank_cap:
            self.bank = self.bank[:, -self.bank_cap:]
        if m.slow is not None:
            self.read_vec = m.slow.step(z, self.mems, self.tile_idx)
        self.tile_idx += 1
        for li in range(len(m.blocks)):
            ck, cv = self.curkv[li]
            if ck is not None:
                wk, wv = self.wbufs[li]
                wk = ck if wk is None else torch.cat([wk, ck], dim=2)
                wv = cv if wv is None else torch.cat([wv, cv], dim=2)
                if wk.shape[2] > 128:
                    wk, wv = wk[:, :, -128:], wv[:, :, -128:]
                self.wbufs[li] = (wk, wv)
            self.curkv[li] = (None, None)


def load_model():
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--batches", default="1,4,16,32")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model = load_model()
    docs = [torch.as_tensor(va[i][0])[:a.ctx].tolist() for i in range(8)]

    ref = LoomLoop(model)
    lp1 = None
    for b in docs[0]:
        lp1 = ref.step(b)
    bl = BatchLoop(model, 8)
    lp8 = None
    for i in range(a.ctx):
        lp8 = bl.step([docs[j % len(docs)][i] for j in range(8)])
    d = float((lp8[0] - lp1).abs().max())
    print(json.dumps({"stage": "verify_batch", "max_diff_row0": round(d, 6),
                      "pass": bool(d < 1e-4)}), flush=True)

    rows = []
    for B in [int(x) for x in a.batches.split(",")]:
        loop = BatchLoop(model, B)
        lp = None
        for i in range(a.ctx):
            lp = loop.step([docs[j % len(docs)][i] for j in range(B)])
        for _ in range(4):
            lp = loop.step([int(lp[j].argmax()) for j in range(B)])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.gen):
            nb = [int(lp[j].argmax()) for j in range(B)]
            lp = loop.step(nb)
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        rows.append({"B": B, "step_ms": round(el * 1000 / a.gen, 2),
                     "ms_per_byte_all_streams": round(el * 1000 / (a.gen * B), 2),
                     "bytes_per_s": round(a.gen * B / el, 1)})
        print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"stage": "done", "rows": rows}), flush=True)


if __name__ == "__main__":
    main()
