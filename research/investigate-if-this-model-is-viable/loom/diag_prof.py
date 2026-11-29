"""Which op allocates the 305 MB per kilobyte.

Sorts retained allocations by op for one forward+backward at B=8, T=512,
d=128, base arm (no organs).
"""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from torch.profiler import profile, ProfilerActivity  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
m = Loom6(d=128, layers=8, heads=4, **ARMS["base"]).to(dev)
ids = torch.randint(1, 256, (8, 512), device=dev)
ids_cpu = ids.cpu()

lg = m(ids, ids_cpu=ids_cpu)
if isinstance(lg, tuple):
    lg = lg[0]
loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
loss.backward()
torch.cuda.synchronize()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             profile_memory=True, record_shapes=True) as prof:
    lg = m(ids, ids_cpu=ids_cpu)
    if isinstance(lg, tuple):
        lg = lg[0]
    loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
    loss.backward()
    torch.cuda.synchronize()

tbl = prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=18)
print(tbl)
print(json.dumps({"peak_mb": round(torch.cuda.max_memory_allocated() / 1e6)}))
