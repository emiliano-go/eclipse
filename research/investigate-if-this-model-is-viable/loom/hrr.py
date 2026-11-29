"""A fixed-key associative store, as a first unit of the retrieval work.

Keys come from the seven bytes before a window and are compositions of fixed
random permutations, so they are orthogonal by construction and hold no learned
state. The value is the sixteen bytes ahead of the key.

That split is the point. Because the keys are fixed, a read cannot drift with
distance: if recall falls with how far back a fact was planted, the keys are at
fault; if it falls with how many facts were written, interference is at fault.
The two curves in bench_hrr.py separate those.

No training. This is the algebra the learned version would sit on, measured
alone so the numbers are not confounded by a trunk.
"""
from __future__ import annotations

import math

import torch

BYTES = 256
WINDOW = 16
CONTEXT = 7


class Store:
    """Superposition memory: M = sum of k v^T, read back as M^T k."""

    def __init__(self, d: int = 512, seed: int = 0, decay: float = 0.0,
                 context: int = CONTEXT):
        if d % WINDOW:
            raise ValueError(f"d={d} must divide into {WINDOW} equal slots")
        self.d = d
        self.slot = d // WINDOW
        self.decay = decay
        self.context = context
        g = torch.Generator().manual_seed(seed)
        # one fixed permutation per byte value, and the vector keys act on
        self.perm = torch.stack([torch.randperm(d, generator=g) for _ in range(BYTES)])
        self.base = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).float()
        # slot codes: a byte is a +-1 vector of self.slot dims, distinct per value
        self.codes = (torch.randint(0, 2, (BYTES, self.slot), generator=g) * 2 - 1).float()
        self.M = torch.zeros(d, d)

    def key(self, context: bytes) -> torch.Tensor:
        """Unitary key from the CONTEXT bytes before a window, newest applied last."""
        if len(context) != self.context:
            raise ValueError(f"key needs {self.context} bytes, got {len(context)}")
        k = self.base.clone()
        for b in context:
            k = k[self.perm[b]]
        return k / math.sqrt(self.d)

    def value(self, window: bytes) -> torch.Tensor:
        if len(window) != WINDOW:
            raise ValueError(f"value needs {WINDOW} bytes, got {len(window)}")
        v = torch.empty(self.d)
        for j, b in enumerate(window):
            v[j * self.slot:(j + 1) * self.slot] = self.codes[b]
        return v

    def write(self, context: bytes, window: bytes) -> None:
        if self.decay:
            self.M.mul_(1.0 - self.decay)
        self.M.add_(torch.outer(self.key(context), self.value(window)))

    def read(self, context: bytes) -> bytes:
        r = self.M.t() @ self.key(context)
        out = bytearray()
        for j in range(WINDOW):
            block = r[j * self.slot:(j + 1) * self.slot]
            out.append(int((self.codes @ block).argmax()))
        return bytes(out)
