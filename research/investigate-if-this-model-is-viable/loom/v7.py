"""LOOM v7 — the copy organs integrated into the model.

v6 (Loom6) carries the gist index (PersistentIndex + summary snapshots) as a
serving-state object. The copy pathway built today (copyfix2.py: streaming
ByteIndex + CopyGate, measured far 2.79 / adjacent ~11 / val CE 0.4692)
lives OUTSIDE the model as a wrapper with a separately-saved gate. v7 folds
it in:

  * CopyGate becomes an nn.Module of the model — its params are in the
    state dict, so ONE checkpoint carries base + gate (loom8_v7.pt).
  * The streaming ByteIndex stays an external serving-state object (same
    pattern as PersistentIndex): it is built from the stream history at
    serve time; nothing about it is needed to reconstruct the weights.
  * forward_mixed() returns full mixed log-probs; forward() keeps the
    Loom6 contract (plain logits) so all existing evals still work.

Identity at graft: CopyGate's final layer is zero-init with a -6 bias, so
an untrained v7 IS the clean v6 (the v5 graft lesson), and the gate
weights from loom8_copygate2.pt load directly (it trained against exactly
this frozen base).
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6  # noqa: E402
from copyfix2 import CopyGate, stream_hits, mixed_lp_full  # noqa: E402


class Loom7(Loom6):
    """v6 + in-model streaming copy gate."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.copy_gate = CopyGate(d_emb=self.d, vocab=260, hidden=32)

    def load_trained_gate(self, gate_sd, strict=False):
        """gate_sd: {'net.0.weight': ...} -> {'copy_gate.net.0.weight': ...}"""
        mapped = {f"copy_gate.{k}": v for k, v in gate_sd.items()}
        missing, unexpected = self.load_state_dict(mapped, strict=strict)
        return missing, unexpected

    def forward(self, ids, ids_cpu=None, ent=None, persistent_index=None,
                sink=None, state=None, state_out=None, keys=None):
        """Loom6 contract unchanged: plain base logits (no copy mixing)."""
        return super().forward(ids, ids_cpu=ids_cpu, ent=ent,
                                persistent_index=persistent_index, sink=sink,
                                state=state, state_out=state_out, keys=keys)

    def forward_mixed(self, ids, ids_cpu=None, ent=None,
                      persistent_index=None, byte_index=None, sub=8,
                      state=None, state_out=None, keys=None):
        """Full mixed log-probs (B, T, vocab): base logits + CopyGate
        output mixing against the streaming ByteIndex. Pass
        byte_index=None to get the unmixed base (gate never opens).

        state=/state_out=/keys= are what make this resumable: pass the
        same state dict back in and a windowed scan reproduces the single
        pass over the whole stream, with the ByteIndex carried in
        byte_index (which this function mutates as it scans).
        """
        logits, _bank = super().forward(ids, ids_cpu=ids_cpu, ent=ent,
                                         persistent_index=persistent_index,
                                         state=state, state_out=state_out,
                                         keys=keys)
        if byte_index is None:
            return F.log_softmax(logits.float(), dim=-1), None
        B, T = ids.shape
        hits, nbs = stream_hits(self, ids, byte_index, sub=sub, keys=keys)
        base_lp = F.log_softmax(logits.float(), dim=-1)
        g = torch.zeros(B * T, 1, device=ids.device)
        hit_flat = hits.reshape(-1)
        sel = hit_flat > 0
        if sel.any():
            lp_sel = base_lp.reshape(B * T, -1)[sel]
            nb_sel = nbs.reshape(-1)[sel]
            h_col = hit_flat[sel][:, None]
            nb_emb = self.emb(nb_sel)
            g[sel] = self.copy_gate(lp_sel, nb_emb, h_col)
        lp = mixed_lp_full(logits.reshape(B * T, -1), nbs.reshape(-1),
                           hit_flat[:, None], g)
        return lp.view(B, T, -1), hits
