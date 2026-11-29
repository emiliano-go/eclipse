import json, sys
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset
from v7 import Loom7
from loomloop import LoomLoop
from copyfix2 import ByteIndex, stream_hits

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
ids = torch.tensor([stream], device=dev)

# batch path
bidx = ByteIndex(table_bits=16, device=dev)
hits_b, _nb = stream_hits(model, ids, bidx)
print(json.dumps({"batch_hits_total": float(hits_b.sum()),
                  "batch_hits_last40": float(hits_b[0, -40:].sum())}))

# loop path
loop = LoomLoop(model)
hit_count = 0
last_hits = []
for i, b in enumerate(stream):
    lp = loop.step(b, copy_on=True)
print(json.dumps({"loop_seq_len": len(loop.ids), "loop_t": loop.t}))
# does the loop's index contain the phrase's key at all?
seq = stream
keys = []
for p in range(311 + 24 - 1, 311 + 24 + 11):
    k = 0
    for b in reversed(seq[p-7:p+1]):
        k = (k * 261 + (b + 1)) & 0xFFFFFFFFFFFFFFFF
    k = k - 2**64 if k >= 2**63 else k
    keys.append(k)
ks = torch.tensor(keys, device=dev)
nb, hit = loop.bidx.retrieve(ks)
print(json.dumps({"loop_index_hits_on_phrase_keys": hit.flatten().tolist(),
                  "values_ok": (nb.tolist() == [seq[p+1] for p in range(311+23, 311+35)]),
                  "got": nb.tolist(),
                  "want": [seq[p+1] for p in range(311+23, 311+35)]}))

