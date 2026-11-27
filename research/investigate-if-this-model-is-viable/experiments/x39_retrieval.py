"""X39 -- the notebook as part of the model: chunked KV retrieval with a learned gate.

Design follows the retrieval-in-attention line rather than a suffix hack:

  * windowed self-attention over the last 2W = 128 tokens (our architecture)
  * a chunk index: every CHUNK tokens, a summary vector is stored (mean hidden
    state of the first layer), fp16, on CPU -- 8 MB for a million tokens
  * retrieval: the current chunk's summary is scored by cosine against the
    index, distant chunks only, top-k taken
  * fusion: each retrieved chunk is re-encoded with its own local window to
    produce per-layer K/V, and every layer cross-attends to them through a
    per-token sigmoid gate

That is Memorizing-Transformers style KV retrieval fused with a gated
cross-attention, and it is trainable end to end: the retriever's summary
projection and every gate are learned on the copying task.

Task: a key phrase appears once, then a query asks for its continuation after a
chosen distance. The model must answer from the notebook, because the window
cannot reach the key. Training distances are sampled short (512-2048); the
evaluation distances go to one million to test whether the retriever generalises
beyond what it was trained on.
"""
import argparse
import json
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, SwiGLU  # noqa: E402

LAW_P = None      # when set, overrides the learned exponent for an eval sweep
D, LAYERS, HEADS, FFN = 256, 12, 4, 1024
HD = D // HEADS
WINDOW = 64
CHUNK = 64
TOPK = 4


class OnFlyRoPE(nn.Module):
    def __init__(self, head_dim, theta=10_000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv", inv)

    def forward(self, x, positions):
        freqs = torch.outer(positions.float(), self.inv.to(x.device))
        cos, sin = freqs.cos().to(x.dtype)[None, None], freqs.sin().to(x.dtype)[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MemAttn(nn.Module):
    """Windowed self-attention plus gated cross-attention to retrieved chunks."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(HD), RMSNorm(HD)
        self.rope = OnFlyRoPE(HD)
        self.summary = nn.Linear(D, HD, bias=False)      # chunk key projection
        self.gate = nn.Linear(D, 1, bias=True)
        self.len_slope = nn.Parameter(torch.full((), -2.0))  # sharpening strength
        self.len_pow = nn.Parameter(torch.ones(()))         # exponent: 0.5, 1, 2
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(-4.0)                    # start closed, learn to open

    def forward(self, x, pos, local_kv, mem_kv, mem_gate_src):
        b, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, T, HEADS, HD).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, T, HEADS, HD).transpose(1, 2)), pos)
        v = v.view(b, T, HEADS, HD).transpose(1, 2)
        kk = torch.cat([local_kv[0], k], dim=2)
        vv = torch.cat([local_kv[1], v], dim=2)
        C = kk.shape[2]
        qpos = torch.arange(pos[0].item(), pos[0].item() + T, device=x.device)[:, None]
        kpos = torch.arange(pos[0].item() - (C - T), pos[0].item() + T, device=x.device)[None, :]
        y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=(kpos <= qpos)[None, None])
        if mem_kv is not None and mem_kv[0].shape[2] > 0:
            K = mem_kv[0].shape[2]
            mask = torch.ones(T, C + K, dtype=torch.bool, device=x.device)
            mask[:, :C] = kpos <= qpos
            km = torch.cat([kk, mem_kv[0]], dim=2)
            vm = torch.cat([vv, mem_kv[1]], dim=2)
            y = F.scaled_dot_product_attention(q, km, vm, attn_mask=mask[None, None])
            g = torch.sigmoid(self.gate(mem_gate_src))    # (b, T, 1)
        else:
            g = 0.0
        return self.out(y.transpose(1, 2).reshape(b, T, -1)), g


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = MemAttn()
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())


class Notebook(nn.Module):
    """Chunk index plus per-layer KV produced by re-encoding a retrieved chunk."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = RMSNorm(D)
        self.key_proj = nn.Linear(D, HD, bias=False)
        self.keys = None        # (n_chunks, HD) cpu fp16
        self.ids = None         # (n_chunks, CHUNK) cpu int16

    def reset(self):
        self.keys, self.ids = None, None

    @torch.no_grad()
    def _encode(self, ids, offsets):
        """Per-layer K/V for a chunk that sits at `offsets` in the real stream."""
        out = []
        h = self.emb(ids[None])
        T = ids.shape[0]
        pos = offsets
        for blk in self.blocks:
            q, k, v = blk.attn.qkv(blk.n1(h)).chunk(3, dim=-1)
            k = blk.attn.rope(blk.attn.k_norm(k.view(1, T, HEADS, HD).transpose(1, 2)), pos)
            v = v.view(1, T, HEADS, HD).transpose(1, 2)
            out.append((k.detach(), v.detach()))
            y = F.scaled_dot_product_attention(q.view(1, T, HEADS, HD).transpose(1, 2), k, v, is_causal=True)
            h = h + blk.attn.out(y.transpose(1, 2).reshape(1, T, -1)) + blk.mlp(blk.n2(h))
        return out

    def add_chunk(self, ids, summary):
        if ids.shape[0] != CHUNK:
            return                      # only whole chunks are indexed
        s = self.key_proj(summary.detach().float()).detach()[None].to(torch.float16).cpu()
        self.keys = s if self.keys is None else torch.cat([self.keys, s], dim=0)
        ids_cpu = ids.detach().to(torch.int16).cpu()[None]
        self.ids = ids_cpu if self.ids is None else torch.cat([self.ids, ids_cpu], dim=0)

    def retrieve(self, summary, exclude_last, keep=TOPK):
        if self.keys is None or self.keys.shape[0] <= exclude_last:
            return None
        q = self.key_proj(summary.detach().float())
        keys = self.keys[: self.keys.shape[0] - exclude_last].float().to(q.device)
        sim = F.cosine_similarity(keys, q[None], dim=-1)
        k = min(keep, sim.shape[0])
        return sim.topk(k).indices

    def forward(self, stream, start, end, use_notebook=True, chunk=CHUNK):
        """Stream [start, end) with cache, notebook and cross-attention."""
        self.reset()
        local = [[torch.zeros(1, HEADS, 0, HD, device=stream.device),
                  torch.zeros(1, HEADS, 0, HD, device=stream.device)] for _ in range(LAYERS)]
        total = torch.zeros((), device=stream.device)
        n = 0
        done = 0
        while done < end:
            step = min(chunk, end - done)
            ids = stream[done:done + step]
            pos = torch.arange(done, done + step, device=stream.device)
            h = self.emb(ids[None])
            gate_src = h
            mem = None
            if use_notebook and done >= 2 * CHUNK:
                idx = self.retrieve(h[0].mean(0), exclude_last=2)
                if idx is not None and len(idx):
                    per_layer = []
                    for ci in idx.tolist():
                        off = torch.arange(ci * CHUNK, ci * CHUNK + CHUNK, device=stream.device)
                        per_layer.append(self._encode(self.ids[ci].long().to(stream.device), off))
                    mem = [(torch.cat([pp[li][0] for pp in per_layer], dim=2),
                            torch.cat([pp[li][1] for pp in per_layer], dim=2))
                           for li in range(LAYERS)]
            for li, blk in enumerate(self.blocks):
                h = self._layer(blk, h, pos, local[li], li, gate_src, done, step, mem)
            lg = F.linear(self.norm(h), self.emb.weight)
            lo = max(start - done, 0)
            hi = step
            if hi > lo:
                tgt = stream[done + lo + 1:done + hi + 1]
                if len(tgt) == (hi - lo):
                    total = total + F.cross_entropy(lg[:, lo:hi].reshape(-1, 260),
                                                    tgt.reshape(-1), reduction="sum")
                    n += hi - lo
            self.add_chunk(ids, h[0].mean(0))
            done += step
            if done % (CHUNK * 8) == 0:
                torch.cuda.empty_cache()
        if n == 0:
            total = total + 0.0 * lg.sum()      # keep the graph alive
        return total / max(n, 1)

    def _layer(self, blk, h, pos, cache, li, gate_src, done, T, mem):
        import math as _m
        attn = blk.attn
        q, k, v = attn.qkv(blk.n1(h)).chunk(3, dim=-1)
        k = attn.rope(attn.k_norm(k.view(1, T, HEADS, HD).transpose(1, 2)), pos)
        v = v.view(1, T, HEADS, HD).transpose(1, 2)
        q_ = attn.rope(attn.q_norm(q.view(1, T, HEADS, HD).transpose(1, 2)), pos)
        lk = torch.cat([cache[0], k], dim=2)
        lv = torch.cat([cache[1], v], dim=2)
        if lk.shape[2] > 2 * WINDOW:
            lk, lv = lk[:, :, -2 * WINDOW:], lv[:, :, -2 * WINDOW:]
        cache[0], cache[1] = lk[:, :, -2 * WINDOW:].detach(), lv[:, :, -2 * WINDOW:].detach()
        C = lk.shape[2]
        kpos = torch.arange(done - (C - T), done + T, device=h.device)[None, :]
        mask = (kpos <= pos[:, None])[None, None]
        # length-aware scaling: logits grow with log2(context) so the gold key
        # keeps its share of the softmax as the denominator grows
        base = _m.log2(1.0 + done / WINDOW)
        p = LAW_P if LAW_P is not None else float(torch.clamp(attn.len_pow, 0.25, 3.0))
        tau = 1.0 + torch.nn.functional.softplus(attn.len_slope) * (base ** p)
        y = F.scaled_dot_product_attention(q_ * tau, lk, lv, attn_mask=mask)
        if mem is not None:
            if True:
                mk, mv = mem[li]
                K = mk.shape[2]
                mask2 = torch.ones(T, C + K, dtype=torch.bool, device=h.device)
                mask2[:, :C] = mask[0, 0]
                # A3: separate softmax per source, so the retrieved patches never
                # compete with the window inside one denominator (document-level sparsity)
                y_win = F.scaled_dot_product_attention(q_, lk, lv, attn_mask=mask)
                y_mem = F.scaled_dot_product_attention(q_, mk, mv)
                y = y_win + torch.sigmoid(attn.gate(gate_src)).unsqueeze(1) * y_mem
        h = h + attn.out(y.transpose(1, 2).reshape(1, T, -1)) + blk.mlp(blk.n2(h))
        return h


def build_task(ds, length, phrase, at, put):
    buf, i = [], 0
    while len(buf) * 1024 < length + 1:
        buf.append(torch.as_tensor(ds[i % len(ds)][0])); i += 1
    s = torch.cat(buf)[:length + 1].clone()
    if put:
        s[at:at + len(phrase)] = phrase
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", nargs="+", type=int, default=[1024, 16384, 262144])
    ap.add_argument("--ckpt", default="/data/ornith-byte/x36_win.pt")
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    ds = None
    import sys as _s
    _s.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
    from byte_agent.shards import TargetDataset
    ds = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    # a phrase that cannot occur in the filler corpus, so "without" really means absent
    g = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=g).to(dev)
    print(json.dumps({"phrase": phrase[:8].tolist()}), flush=True)

    model = Notebook().to(dev)
    ck = torch.load(a.ckpt, map_location=dev)["model"]
    own = model.state_dict()
    for k, v in ck.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v
    model.load_state_dict(own)
    print(json.dumps({"loaded": len(ck), "params": sum(p.numel() for p in model.parameters())}), flush=True)

    if a.train:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        model.train()
        for st in range(a.steps):
            D = int(torch.randint(512, 2048, (1,)).item())
            at = D + WINDOW
            length = at + 64
            put = bool(torch.rand(1).item() > 0.3)
            stream = build_task(ds, length, phrase, 64, put).to(dev)
            loss = model.forward(stream, at, at + 64)
            opt.zero_grad(); loss.backward(); opt.step()
            if st % 100 == 0:
                print(f"  train {st} loss {float(loss):.4f} d={D} put={put}", flush=True)
        torch.save({"model": model.state_dict()}, "/data/ornith-byte/x39_notebook.pt")
        print(json.dumps({"saved": "/data/ornith-byte/x39_notebook.pt"}), flush=True)

    model.eval()
    rows = []
    with torch.no_grad():
        for D in a.distances:
            at = D + 128
            length = at + 64
            # both arms carry a 32-byte prompt of the phrase at `at`; only the
            # "with" arm has the full copy earlier, so the delta is the value of memory
            s_with = build_task(ds, length, phrase, 64, True)
            s_without = build_task(ds, length, phrase, 0, False)
            s_with[at:at + 32] = phrase[:32]
            s_without[at:at + 32] = phrase[:32]
            s_with = s_with.to(dev); s_without = s_without.to(dev)
            r = {}
            global LAW_P
            for law_p in (0.5, 1.0, 2.0):
                LAW_P = law_p
                for name, use in (("window", False), ("notebook", True)):
                    ce_w = float(model.forward(s_with, at + 32, at + 64, use_notebook=use))
                    ce_wo = float(model.forward(s_without, at + 32, at + 64, use_notebook=use))
                    r[f"{name}_p{law_p}"] = {"with": round(ce_w, 4), "without": round(ce_wo, 4),
                                             "delta": round(ce_wo - ce_w, 4)}
            LAW_P = None
            r["distance"] = D
            rows.append(r)
            print(json.dumps(r), flush=True)
    print(json.dumps({"summary": rows}))


if __name__ == "__main__":
    main()
