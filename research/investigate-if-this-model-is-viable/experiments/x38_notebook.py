"""X38 -- the notebook, inside the model.

A windowed decoder that also carries a retrieval notebook:
  - every position is indexed as an n-gram key -> position
  - for each new chunk, the tail n-gram is looked up in the notebook
  - the retrieved span is encoded (its per-layer K/V are computed) and those
    keys are appended to the window's attention context

This is retrieval inside attention, not a copy shortcut: the retrieved tokens go
through the same layers and the model decides how much to use them.

Measured at distances up to 1M with the same paired copy test as X37, so the
numbers are directly comparable: X37 showed delta exactly 0.0000 beyond 128
tokens without a notebook.
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from x26_decode import Decoder  # noqa: E402
from x36_longctx import OnFlyRoPE, WINDOW, chunk_step  # noqa: E402

NGRAM = 16


def layer_kv(model, tokens, positions):
    """Per-layer K/V for a short span, run through the same weights."""
    out = []
    h = model.emb(tokens[None])
    T = tokens.shape[0]
    for blk in model.blocks:
        hs, hd = blk.attn.n_heads, blk.attn.head_dim
        q, k, v = blk.attn.qkv(blk.n1(h)).chunk(3, dim=-1)
        q = blk.attn.rope(blk.attn.q_norm(q.view(1, T, hs, hd).transpose(1, 2)), positions)
        k = blk.attn.rope(blk.attn.k_norm(k.view(1, T, hs, hd).transpose(1, 2)), positions)
        v = v.view(1, T, hs, hd).transpose(1, 2)
        out.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + blk.attn.out(y.transpose(1, 2).reshape(1, T, -1)) + blk.mlp(blk.n2(h))
    return out


def chunk_with_extra(model, x, pos, done, extras, chunk_len):
    """chunk_step with extra retrieved keys appended to every layer's context."""
    caches = model.caches
    h = x
    T = chunk_len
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
        if extras is not None and li < len(extras):
            ek, ev = extras[li]
            kk = torch.cat([kk, ek], dim=2)
            vv = torch.cat([vv, ev], dim=2)
            K = kk.shape[2]
            qpos = torch.arange(done, done + T, device=x.device)[:, None]
            kpos = torch.arange(done - (C - T), done + T, device=x.device)[None, :]
            mask = torch.ones(T, K, dtype=torch.bool, device=x.device)
            mask[:, :C] = kpos <= qpos          # retrieved keys are always visible
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None])
        else:
            qpos = torch.arange(done, done + T, device=x.device)[:, None]
            kpos = torch.arange(done - (C - T), done + T, device=x.device)[None, :]
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=(kpos <= qpos)[None, None])
        h = h + blk.attn.out(y.transpose(1, 2).reshape(b, T, -1)) + blk.mlp(blk.n2(h))
    return F.linear(model.norm(h), model.emb.weight)


def run_with_notebook(model, stream, start, end, dev, span=48, chunk=256, fine=16):
    """Stream through the model, consulting the notebook for every chunk.

    Chunks are coarse except around the measured span, where they shrink to
    `fine` so that the query n-gram actually appears at a chunk boundary and the
    notebook can fire while the phrase is being read.
    """
    stream = stream.to(dev)
    notebook = {}
    model.reset()
    total = n = 0.0
    done = 0
    while done < end:
        near = (start - 2 * chunk) <= done <= end
        step = min(fine if near else chunk, end - done)
        key = tuple(stream[max(done - NGRAM, 0):done].tolist()) if done >= NGRAM else None
        extras = None
        pos_list = notebook.get(key) if key is not None else None
        if pos_list:
            far = [p for p in pos_list if p < done - 512]
            q = far[0] if far else None
        else:
            q = None
            q0 = max(0, q - 8)
            span_toks = stream[q0:q0 + span]
            if span_toks.numel() == span:
                extras = layer_kv(model, span_toks, torch.arange(q0, q0 + span, device=dev))
        x = model.emb(stream[done:done + step][None])
        pos = torch.arange(done, done + step, device=dev)
        lg = chunk_with_extra(model, x, pos, done, extras, step)
        for i in range(NGRAM):
            p = done - NGRAM + i
            if p >= 0:
                notebook.setdefault(tuple(stream[p:p + NGRAM].tolist()), []).append(p)
        lo = max(start - done, 0)
        hi = step
        if hi > lo:
            tgt = stream[done + lo + 1:done + hi + 1]
            if len(tgt) == (hi - lo):
                total += float(F.cross_entropy(lg[:, lo:hi].reshape(-1, 260),
                                               tgt.reshape(-1), reduction="sum"))
                n += (hi - lo)
        done += step
    return total / max(n, 1)


def run_plain(model, stream, start, end, dev, chunk=256):
    stream = stream.to(dev)
    model.reset()
    total = n = 0.0
    done = 0
    while done < end:
        step = min(chunk, end - done)
        x = model.emb(stream[done:done + step][None])
        pos = torch.arange(done, done + step, device=dev)
        lg = chunk_step(model, x, pos, done)
        lo = max(start - done, 0)
        hi = step
        if hi > lo:
            tgt = stream[done + lo + 1:done + hi + 1]
            if len(tgt) == (hi - lo):
                total += float(F.cross_entropy(lg[:, lo:hi].reshape(-1, 260),
                                               tgt.reshape(-1), reduction="sum"))
                n += (hi - lo)
        done += step
    return total / max(n, 1)


def build(ds, length, phrase, at, put):
    buf, i = [], 0
    while len(buf) * 1024 < length + 1:
        buf.append(torch.as_tensor(ds[i % len(ds)][0]))
        i += 1
    s = torch.cat(buf)[:length + 1].clone()
    if put:
        s[at:at + len(phrase)] = phrase
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", nargs="+", type=int, default=[1024, 16384, 262144])
    ap.add_argument("--ckpt", default="/data/ornith-byte/x36_win.pt")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    ds = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    phrase = torch.as_tensor(ds[7][0])[:64].clone()

    model = Decoder("window").to(dev)
    for blk in model.blocks:
        blk.attn.rope = OnFlyRoPE(blk.attn.head_dim).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
    model.eval()

    rows = []
    with torch.no_grad():
        for D in a.distances:
            at = D + 128
            length = at + 64
            s_with = build(ds, length, phrase, 64, True)
            s_without = build(ds, length, phrase, 0, False)
            ce_plain = (run_plain(model, s_with, at, at + 64, dev),
                        run_plain(model, s_without, at, at + 64, dev))
            ce_nb = (run_with_notebook(model, s_with, at, at + 64, dev),
                     run_with_notebook(model, s_without, at, at + 64, dev))
            rows.append({
                "distance": D,
                "plain_with": round(ce_plain[0], 4), "plain_without": round(ce_plain[1], 4),
                "plain_delta": round(ce_plain[1] - ce_plain[0], 4),
                "nb_with": round(ce_nb[0], 4), "nb_without": round(ce_nb[1], 4),
                "nb_delta": round(ce_nb[1] - ce_nb[0], 4),
            })
            print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"summary": rows}))


if __name__ == "__main__":
    main()
