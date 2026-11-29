"""How good does it get with more training? BPB curve + text samples."""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from loomloop import LoomLoop  # noqa: E402
from writegood import render  # noqa: E402

dev = "cuda"


def sample(model, prompt, n, k=16, temp=1.0):
    loop = LoomLoop(model)
    lp = None
    for b in prompt:
        lp = loop.step(b)
    out = []
    for _ in range(n):
        top = torch.topk(lp, k)
        p = torch.softmax(top.values / temp, -1)
        nb = int(top.indices[torch.multinomial(p, 1)])
        out.append(nb)
        lp = loop.step(nb)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--out", default="/data/ornith-byte/loom8_long.pt")
    a = ap.parse_args()

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", dict(levels=4, gdn2=True, use_index=True,
                              exact_every=4, moe=True, zp=True))
    model = Loom7(d=128, layers=8, **kw).to(dev)
    model.load_state_dict({k: v for k, v in ck["model"].items()
                           if k in model.state_dict()}, strict=False)
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    prompt = torch.as_tensor(va[1][0])[:256].tolist()
    t0 = time.time()
    ces = []
    for st in range(a.steps):
        idx = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024]
                           for i in idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(ids, ids_cpu=ids.cpu())
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                   ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ces.append(float(loss.detach()))
        if st % 200 == 0 and st:
            print(json.dumps({"step": st,
                              "train_ce": round(sum(ces[-200:]) / 200, 4),
                              "sec": round(time.time() - t0)}), flush=True)
        if st and st % a.eval_every == 0:
            model.eval()
            with torch.no_grad():
                tot, n = 0.0, 0
                for i in range(a.val_docs):
                    v = torch.as_tensor(va[i][0])[None].to(dev)
                    lg, _ = model(v, ids_cpu=v.cpu())
                    tot += float(F.cross_entropy(
                        lg[:, :-1].reshape(-1, 260).float(),
                        v[:, 1:].reshape(-1))) * (v.shape[1] - 1)
                    n += v.shape[1] - 1
                val_ce = tot / n
                txt = sample(model, prompt, 96)
            model.train()
            print(json.dumps({"step": st, "val_ce": round(val_ce, 4),
                              "bpb": round(val_ce / 0.6931472, 4),
                              "sample": render(txt)}), flush=True)
            torch.save({"model": model.state_dict(), "arm": "long",
                        "arm_kw": kw, "gates": ck.get("gates", {}),
                        "steps": st}, a.out)
    print(json.dumps({"stage": "done", "steps": a.steps,
                      "sec": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()