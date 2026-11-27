"""X8 -- can the injection head USE correct memory, given a long document?

The corpus documents are shorter than one window, so X7's bank could only
return unrelated text. Here one synthetic document of 48k native symbols is
built from real val-full windows and planted with pairs:

    [needle N][continuation C]  at position s
    [needle N][other bytes D]   at position t = s + d      (d = 2k/8k/16k)

The model sees N at t and must predict C, which it can only know from the
earlier occurrence. Memory = the 16 states at s..s+15 (oracle retrieval: what a
perfect bank would return). Conditions: base / oracle memory / random memory.

If even oracle memory cannot help, the pathway is unusable on this model. If it
helps, the only open question is retrieval quality, already measured in X4.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from e0_trained_keys import load_model  # noqa: E402
from x7_inject_native import Inj, forward  # noqa: E402

VAL = "/data/ornith-byte/targets/val-full"
SEQ, N_WIN = 1024, 96
DISTS = (2048, 8192, 16384)
N_PAIRS_PER_D = 40
STEPS = int(os.environ.get("STEPS", 900))
LR = float(os.environ.get("LR", 1e-3))
GATE0 = float(os.environ.get("GATE0", 0.0))
CONT = 8


def build_stream():
    ds = TargetDataset(VAL, seq_len=SEQ)
    syms = []
    for i in range(N_WIN):
        s, t, n, d = ds[i]
        syms.append(np.asarray(s, dtype=np.int64))
    return np.concatenate(syms)


def plant(data, rng):
    """Return pairs (s, t, cont_start) with continuation targets."""
    pairs = []
    span = len(data) // (len(DISTS) * N_PAIRS_PER_D * 2)
    for d in DISTS:
        for _ in range(N_PAIRS_PER_D):
            t = None
            for _try in range(200):
                cand = int(rng.integers(d + 2048, len(data) - 2048))
                off = (cand + CONT) % SEQ
                if 16 <= off <= SEQ - 32:
                    t = cand
                    break
            if t is None:
                continue
            s = t - d
            if data[s:s + CONT].tolist() == data[t:t + CONT].tolist():
                continue
            needle = rng.integers(65, 91, CONT)          # A-Z, in-distribution bytes
            cont = rng.integers(65, 91, CONT)
            other = rng.integers(97, 123, CONT)          # a-z, different
            data[s:s + CONT] = needle
            data[s + CONT:s + 2 * CONT] = cont
            data[t:t + CONT] = needle
            data[t + CONT:t + 2 * CONT] = other
            pairs.append((s, t, d))
    return pairs


def states_all(model, data, dev):
    out, store = [], {}
    h = model.blocks[5].register_forward_hook(
        lambda m, i, o: store.__setitem__("z", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        for i in range(0, len(data) - SEQ + 1, SEQ):
            store.clear()
            ids = torch.tensor(data[i:i + SEQ], dtype=torch.long, device=dev)[None]
            model(ids)
            out.append(store["z"][0].half().cpu())
    h.remove()
    return out                                  # list of (SEQ, d)


def memory_for(states, s, CONT=CONT):
    w, off = divmod(s, SEQ)
    return states[w][off:off + 2 * CONT].float()      # (2*CONT, d)


def window_ids(data, t, dev):
    w = t // SEQ
    return torch.tensor(data[w * SEQ:(w + 1) * SEQ], dtype=torch.long, device=dev)[None], w


def masked_ce(logits, data, t, dev):
    w = t // SEQ
    lo, hi = (t + CONT) - w * SEQ, (t + 2 * CONT) - w * SEQ
    tgt = torch.tensor(data[w * SEQ + lo:w * SEQ + hi], dtype=torch.long, device=dev)
    # logits[i] predicts symbol i+1, so align by one
    return F.cross_entropy(logits[0, lo - 1:hi - 1].float(), tgt)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    data = build_stream()
    pairs = plant(data, rng)
    train_p = [p for p in pairs if p[1] < len(data) // 2]
    eval_p = [p for p in pairs if p[1] >= len(data) // 2]
    print(f"stream {len(data)} symbols | {len(train_p)} train pairs, {len(eval_p)} eval pairs")

    model = load_model().to(dev).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    S = states_all(model, data, dev)
    print(f"states: {len(S)} windows of {S[0].shape}")

    inj = Inj(576, (6, 7)).to(dev)
    with torch.no_grad():
        inj.gate["6"].fill_(GATE0); inj.gate["7"].fill_(GATE0)
    opt = torch.optim.AdamW(inj.parameters(), lr=LR)

    for step in range(STEPS):
        s, t, d = train_p[int(torch.randint(0, len(train_p), (1,)))]
        ids, w = window_ids(data, t, dev)
        mem = memory_for(S, s)[None].to(dev)
        loss = masked_ce(forward(model, inj, ids, mem), data, t, dev)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0:
            print(f"  step {step:4d} ce {loss.item():.3f} "
                  f"gates {[round(float(torch.sigmoid(inj.gate[str(L)])),3) for L in (6,7)]}")

    print("\nheld-out needles (CE on the 8 continuation symbols):")
    conds = {"base": None, "oracle": "oracle", "random": "random"}
    res = {k: [] for k in conds}
    with torch.no_grad():
        for s, t, d in eval_p:
            ids, w = window_ids(data, t, dev)
            for name, mode in conds.items():
                mem = None
                if mode == "oracle":
                    mem = memory_for(S, s)[None].to(dev)
                elif mode == "random":
                    # different states entirely: the source region of another needle
                    s2 = eval_p[(eval_p.index((s, t, d)) + 7) % len(eval_p)][0]
                    mem = memory_for(S, s2)[None].to(dev)
                res[name].append(float(masked_ce(forward(model, inj, ids, mem), data, t, dev)))
    base = np.array(res["base"])
    for name in ("oracle", "random"):
        arr = np.array(res[name])
        dlt = arr - base
        se = dlt.std(ddof=1) / np.sqrt(len(dlt))
        print(f"  {name:7s} CE {arr.mean():.3f}  base {base.mean():.3f}  "
              f"delta {dlt.mean():+.4f} +- {se:.4f} ({dlt.mean()/max(se,1e-12):+.1f} sigma)")
    print(f"  gates {[round(float(torch.sigmoid(inj.gate[str(L)])),3) for L in (6,7)]}")


if __name__ == "__main__":
    main()
