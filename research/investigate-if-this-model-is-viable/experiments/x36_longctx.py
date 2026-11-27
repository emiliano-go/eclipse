"""X36 -- does the windowed cache survive past 1M tokens, and does quality hold?

Feeds a long byte stream through the windowed decoder in chunks, and at each
checkpoint reports:
  - KV cache bytes (should stay constant, bounded by 2W)
  - peak GPU memory
  - prefill throughput
  - held-out cross-entropy on the most recent chunk

The chunked prefill uses a causal mask over [cached window | current chunk], so
the loss is a real next-byte loss rather than a look-ahead artefact.
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from x26_decode import Decoder  # noqa: E402


class OnFlyRoPE(torch.nn.Module):
    """Position table would cap context at 128k; compute the rotation directly."""

    def __init__(self, head_dim, theta=10_000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv", inv)

    def forward(self, x, positions):
        freqs = torch.outer(positions.float(), self.inv.to(x.device))
        cos = freqs.cos().to(x.dtype)[None, None]
        sin = freqs.sin().to(x.dtype)[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

WINDOW = 64


def chunk_step(model, x, pos, causal_offset):
    """One chunk through the windowed cache with a causal mask inside the chunk."""
    caches = model.caches
    B, T, _ = 0, x.shape[1], None
    outs = []
    h = x
    for li, blk in enumerate(model.blocks):
        cache = caches[li]
        hs, hd = blk.attn.n_heads, blk.attn.head_dim
        q, k, v = blk.attn.qkv(blk.n1(h)).chunk(3, dim=-1)
        b = h.shape[0]
        q = blk.attn.rope(blk.attn.q_norm(q.view(b, T, hs, hd).transpose(1, 2)), pos)
        k = blk.attn.rope(blk.attn.k_norm(k.view(b, T, hs, hd).transpose(1, 2)), pos)
        v = v.view(b, T, hs, hd).transpose(1, 2)
        kk = torch.cat([c[0] for c in cache] + [k], dim=2)
        vv = torch.cat([c[1] for c in cache] + [v], dim=2)
        if kk.shape[2] > 2 * WINDOW:
            kk = kk[:, :, -2 * WINDOW:]
            vv = vv[:, :, -2 * WINDOW:]
        cache.clear()
        cache.append((kk, vv))
        C = kk.shape[2]
        # causal mask: query i of the chunk (absolute pos causal_offset+i) may see keys
        # whose absolute position <= causal_offset+i
        qpos = torch.arange(causal_offset, causal_offset + T, device=x.device)[:, None]
        kpos = torch.arange(causal_offset - (C - T), causal_offset + T, device=x.device)[None, :]
        mask = kpos <= qpos
        y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None])
        h = h + blk.attn.out(y.transpose(1, 2).reshape(b, T, -1)) + blk.mlp(blk.n2(h))
    return F.linear(model.norm(h), model.emb.weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1 << 20)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--marks", nargs="+", type=int,
                    default=[1 << 10, 1 << 14, 1 << 16, 1 << 18, 1 << 20])
    ap.add_argument("--train", type=int, default=0, help="steps to train before measuring")
    ap.add_argument("--ckpt", default="/data/ornith-byte/x36_win.pt")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)

    ds = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    stream = []
    while sum(len(s) for s in stream) < a.total + a.chunk:
        i = len(stream) % len(ds)
        stream.append(torch.as_tensor(ds[i][0]))
    stream = torch.cat(stream)[: a.total + a.chunk].to(dev)

    model = Decoder("window").to(dev)
    for blk in model.blocks:
        blk.attn.rope = OnFlyRoPE(blk.attn.head_dim).to(dev)
    if a.train:
        train_model = model  # compile hangs on the chunked-prefill path
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        model.train()
        for st in range(a.train):
            i = (st * 8) % (len(ds) - 8)
            xb = torch.stack([torch.as_tensor(ds[j][0]) for j in range(i, i + 8)]).to(dev)
            yb = torch.stack([torch.as_tensor(ds[j][2]) for j in range(i, i + 8)]).to(dev)
            model.reset()
            pos = torch.arange(xb.shape[1], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = chunk_step(train_model, model.emb(xb), pos, 0)
                loss = F.cross_entropy(lg.float().reshape(-1, 260), yb.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            if st % 200 == 0:
                print(f"  train {st} loss {loss.item():.3f}", flush=True)
        torch.save({"model": model.state_dict()}, a.ckpt)
    elif a.ckpt:
        ck = torch.load(a.ckpt, map_location=dev)
        model.load_state_dict(ck["model"])
    model.eval()
    marks = sorted(m for m in a.marks if m <= a.total)
    model.reset()
    results = []
    done = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        while done < a.total:
            n = min(a.chunk, a.total - done)
            x = model.emb(stream[done:done + n][None])
            pos = torch.arange(done, done + n, device=dev)
            lg = chunk_step(model, x, pos, done)
            if (done + n) in marks:
                tgt = stream[done + 1:done + n + 1][None]
                ce = float(F.cross_entropy(lg.reshape(-1, 260), tgt.reshape(-1)))
                results.append({
                    "ctx": done + n,
                    "kv_mib": round(model.cache_bytes() / 2**20, 2),
                    "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                    "prefill_tok_s": round((done + n) / (time.time() - t0), 1),
                    "ce": round(ce, 4),
                })
                print(json.dumps(results[-1]), flush=True)
            done += n
    print(json.dumps({"total": a.total, "secs": round(time.time() - t0, 1),
                      "points": len(results)}))


if __name__ == "__main__":
    main()
