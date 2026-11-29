"""Does the fixed-state loop WRITE WELL? Decoder sweep + quality metrics."""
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
from loomloop import LoomLoop  # noqa: E402

dev = "cuda"
EOT = 256


def render(bs):
    out = []
    for b in bs:
        if b == EOT:
            out.append(" ")
        elif b == 10:
            out.append("\n")
        elif 32 <= b < 127:
            out.append(chr(b))
        else:
            out.append(".")
    return "".join(out)


def pick(lp, recent, ng, mode, k, temp, rp):
    if mode == "greedy":
        return int(lp.argmax())
    v = lp.clone()
    if rp > 0 and recent:
        idx = torch.tensor(sorted(set(recent)), device=v.device)
        v[idx] = v[idx] - rp
    if ng is not None:
        banned = ng.get(tuple(recent[-3:]))
        if banned:
            b = torch.tensor(sorted(banned), device=v.device)
            v[b] = v[b] - 1e9
    top = torch.topk(v, k)
    p = torch.softmax(top.values / max(temp, 1e-6), -1)
    if not torch.isfinite(p).all() or float(p.sum()) <= 0:
        return int(lp.argmax())
    return int(top.indices[torch.multinomial(p, 1)])


@torch.no_grad()
def generate(model, prompt, n, mode, k=16, temp=0.9, rp=0.0, use_ng=False):
    loop = LoomLoop(model)
    lp = None
    for b in prompt:
        lp = loop.step(b)
    seq = list(prompt)
    ng = {} if use_ng else None
    if use_ng:
        for i in range(len(prompt) - 3):
            ng.setdefault(tuple(prompt[i:i + 3]), set()).add(prompt[i + 3])
    out = []
    recent = list(prompt[-48:])
    t0 = time.time()
    for _ in range(n):
        nb = pick(lp, recent, ng, mode, k, temp, rp)
        out.append(nb)
        seq.append(nb)
        if use_ng and len(seq) >= 4:
            ng.setdefault(tuple(seq[-4:-1]), set()).add(nb)
        recent = (recent + [nb])[-48:]
        lp = loop.step(nb)
    return out, time.time() - t0


@torch.no_grad()
def self_nats(model, prompt, gen):
    ids = torch.tensor([prompt + gen], device=dev)
    lg, _ = model(ids, ids_cpu=ids.cpu())
    lo = len(prompt) - 1
    preds = lg[0, lo:-1].reshape(-1, 260).float()
    tgt = ids[0, lo + 1:].reshape(-1)
    return float(F.cross_entropy(preds, tgt))


def stats(gen):
    n4 = max(1, len(gen) - 3)
    d4 = len(set(tuple(gen[i:i + 4]) for i in range(max(0, len(gen) - 3)))) / n4
    run = best = 1
    for i in range(1, len(gen)):
        run = run + 1 if gen[i] == gen[i - 1] else 1
        best = max(best, run)
    return round(d4, 3), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--prompt_doc", type=int, default=1)
    ap.add_argument("--prompt_len", type=int, default=256)
    ap.add_argument("--gen_len", type=int, default=192)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--rp", type=float, default=1.2)
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    prompt = torch.as_tensor(va[a.prompt_doc][0])[:a.prompt_len].tolist()
    print(json.dumps({"stage": "prompt", "text": render(prompt)}), flush=True)

    modes = [
        ("greedy", dict(mode="greedy")),
        ("topk", dict(mode="topk", k=a.topk, temp=a.temp)),
        ("topk+rp", dict(mode="topk", k=a.topk, temp=a.temp, rp=a.rp)),
        ("topk+rp+ng", dict(mode="topk", k=a.topk, temp=a.temp, rp=a.rp, use_ng=True)),
    ]
    rows = []
    for name, kw in modes:
        sn, dts, last = [], [], None
        for _ in range(a.samples):
            g, dt = generate(model, prompt, a.gen_len, **kw)
            sn.append(self_nats(model, prompt, g))
            dts.append(dt)
            last = g
        d4, mr = stats(last)
        rows.append({"decoder": name,
                     "self_nats": round(sum(sn) / len(sn), 4),
                     "distinct4": d4, "max_run": mr,
                     "bytes_per_s": round(a.gen_len / (sum(dts) / len(dts)), 1)})
        print(json.dumps({"stage": "sample", "decoder": name,
                          "text": render(last)}), flush=True)
    print(json.dumps({"stage": "summary", "gen_len": a.gen_len,
                      "real_text_self_nats": 0.4996, "rows": rows}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
