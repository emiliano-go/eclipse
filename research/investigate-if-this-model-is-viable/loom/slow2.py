"""Bounded-gate slow path + instrumentation — review 2, concerns C3/C5.

The stability derivation the reviewer asked for (C5):

  update:   M <- b*M + w*upd,   upd = (v - M k_hat) k_hat^T,
            v in [-1,1]^d (tanh), ||k_hat||_2 = 1 (normalized keys)

  per-entry bound, steady state:
      |M| <= w*|upd| / (1 - b),   |upd| <= |v| + |M k_hat| <= 1 + |M|
      =>  |M| (1 - b - w) <= w

  v2's gates make b, w independent, so nothing prevents b -> 0, w -> 1 and
  1 - b - w <= 0: UNBOUNDED growth, silent SNR death (reads stay tanh-bounded,
  so no NaN — the failure is information loss, which is why the NaN claim in
  the report was narrowed).

  This module's bounded gates make the constraint structural:
      b = b_floor + (1 - b_floor) * sigmoid(erase(z)),   b_floor = 0.5
      w = (1 - b) * sigmoid(write(z))
  so b + w <= 1 always, hence 1 - b - w >= (1 - b)(1 - sigmoid(write)) > 0,
  giving the closed-form bound

      |M| <= sigma_w / (1 - sigma_w)  <= 9 for sigma_w <= 0.9

  independent of the number of writes. The bound is per entry and worst-case;
  measured norms are expected to sit far below it.

Instrumentation: per-level Frobenius norms, erase/write gate means, read
saturation fraction (|tanh| > 0.95), and the analytic bound per config —
logged per tile so long-stream drift is directly observable (C5).
"""
import torch
import torch.nn as nn


class BoundedSlowPath(nn.Module):
    def __init__(self, d, levels=4, branch=4, b_floor=0.5):
        super().__init__()
        self.levels, self.branch, self.d, self.b_floor = levels, branch, d, b_floor
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.read_proj = nn.Linear(d, d, bias=False)
        self.gates = nn.Parameter(torch.tensor([1.0, 0.5, 0.25, 0.125][:levels]))
        self.erase_g = nn.Linear(d, d)
        self.write_g = nn.Linear(d, d)
        self.stats = {"norms": [], "erase": [], "write": [], "sat": []}

    def level_for(self, tile_idx):
        for lvl in range(self.levels - 1, 0, -1):
            if (tile_idx + 1) % (self.branch ** lvl) == 0:
                return lvl
        return 0

    def bound(self):
        """Worst-case per-entry magnitude bound from the gate coupling."""
        # stats["write"][-1] is the sigma_w vector (d,) for the last step
        sigma_w_max = 1.0
        if self.stats["write"]:
            sigma_w_max = max(self.stats["write"][-1])
        return sigma_w_max / max(1.0 - sigma_w_max, 1e-6)

    def fresh_mems(self, B, dev, dtype):
        return [torch.zeros(B, self.d, self.d, device=dev, dtype=dtype)
                for _ in range(self.levels)]

    def step(self, z, mems, tile_idx):
        q = self.wq(z)
        read = torch.zeros_like(q)
        for l in range(self.levels):
            read = read + self.gates[l] * torch.einsum("bij,bj->bi", mems[l], q)
        lvl = self.level_for(tile_idx)
        k = self.wk(z)
        v = torch.tanh(self.wv(z))
        kh = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        M = mems[lvl]
        mk = torch.einsum("bij,bj->bi", M, kh)
        upd = torch.einsum("bi,bj->bij", v - mk, kh)
        b = self.b_floor + (1.0 - self.b_floor) * torch.sigmoid(self.erase_g(z))
        w = (1.0 - b) * torch.sigmoid(self.write_g(z))
        mems[lvl] = b[:, :, None] * M + w[:, :, None] * upd
        out = torch.tanh(self.read_proj(read))
        with torch.no_grad():
            self.stats["norms"].append([float(m.norm()) for m in mems])
            self.stats["erase"].append(b.mean(0).tolist())
            self.stats["write"].append((w / (1.0 - b).clamp(min=1e-6)).mean(0).tolist())
            self.stats["sat"].append(float((out.abs() > 0.95).float().mean()))
        return out
