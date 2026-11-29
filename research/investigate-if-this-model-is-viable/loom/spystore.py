import json, sys
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset
from v7 import Loom7
from loomloop import LoomLoop

dev = "cuda"
va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev, weights_only=False)
model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
model.load_state_dict(ck["model"])
for n, v in ck.get("gates", {}).items():
    if n in model.gates.names:
        model.gates.open_(n, value=v)

d0 = torch.as_tensor(va[0][0])[:1024].tolist()
d1 = torch.as_tensor(va[2][0])[:2048].tolist()
stream = d0 + d1 + d0[311:311+24]

loop = LoomLoop(model)
log = []
orig = loop.bidx.store
def spy(keys, vals):
    log.append((int(keys[0]), int(vals[0])))
    return orig(keys, vals)
loop.bidx.store = spy
for b in stream:
    loop.step(b, copy_on=True)

# for each logged (key,val): find which position p has that key, and what val should be
def key_at(seq, p):
    k = 0
    for b in reversed(seq[p-7:p+1]):
        k = (k * 261 + (b + 1)) & 0xFFFFFFFFFFFFFFFF
    return k - 2**64 if k >= 2**63 else k

pos_of = {}
for p in range(7, len(stream)):
    pos_of[key_at(stream, p)] = p
bad = 0
samples = []
for k, v in log[-6:]:
    p = pos_of.get(k)
    if p is None:
        samples.append({"key": k, "stored": v, "p": None})
        continue
    want = stream[p + 1] if p + 1 < len(stream) else None
    ok = (want == v)
    if not ok:
        bad += 1
    samples.append({"p": p, "stored": v, "want": want, "ok": ok})
print(json.dumps({"n_stores": len(log), "bad_last6": bad, "samples": samples}))

