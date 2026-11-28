"""The full Sleep cycle from Behrouz et al. 2606.03979, mapped to LOOM.

The paper's two integrated stages:

  Stage 1 — MEMORY CONSOLIDATION (NREM):
    Knowledge Seeding: an upward distillation that transfers knowledge from
    higher-frequency (faster) memory blocks to lower-frequency (slower)
    ones. The teacher = the model before consolidation; the student = the
    model with a newly-expanded (or updated) slow block. Only the slow
    block's parameters are trained (everything else frozen, preventing
    catastrophic forgetting). After consolidation, the faster block's
    transferable parameters are reset (synaptic pruning).

  Stage 2 — DREAMING (REM):
    The model generates synthetic data from its own knowledge, scores each
    sample by gradient importance, selects top-k plus random diversity,
    and fine-tunes on the selected samples. Random expert selection mixes
    knowledge from irrelevant domains to explore novel connections.

LOOM's mapping (the paper's CMS blocks → our organs):
  faster block  = the summary bank (episodic, per-stream, high-frequency)
  slower block = the delta-rule levels (working set, persistent)
  Knowledge Seeding = distil the bank's content into the delta state
  Dreaming = generate synthetic retrieval events from bank patterns
  Pruning = clear stale bank slots (free the episodic memory for new data)
"""
import random

import torch
import torch.nn.functional as F


class FullSleepCycle:
    """The two-stage sleep, faithful to the paper's algorithm."""

    def __init__(self, model, lr_consolidate=1e-4, lr_dream=3e-4):
        self.model = model
        self.lr_c = lr_consolidate
        self.lr_d = lr_dream

    def stage1_consolidate(self, bank_entries, n_steps=5):
        """NREM: Knowledge Seeding — distil the bank into the delta state.

        The teacher = the model with its current delta state.
        The student = the model with the delta state being updated.
        Only the slow path's parameters are trained; everything else is
        frozen, preventing catastrophic forgetting (the paper's core design).
        """
        if not bank_entries or self.model.slow is None:
            return {"consolidated": 0, "steps": 0, "loss": []}
        dev = next(self.model.parameters()).device
        slow_params = list(self.model.slow.parameters())
        opt = torch.optim.AdamW(slow_params, lr=self.lr_c, weight_decay=0.01)
        losses = []
        B = bank_entries[0].shape[0] if bank_entries[0].dim() > 1 else 1
        # the delta state persists ACROSS consolidation steps (the paper's
        # whole point: the slow block is the stable long-term memory)
        mems = self.model.slow.fresh_mems(B, dev, torch.float32)
        for step in range(n_steps):
            total = 0.0
            for i, entry in enumerate(bank_entries):
                z = entry.detach().to(dev)
                if z.dim() == 1:
                    z = z.unsqueeze(0)
                # the consolidation objective: the delta state's READ
                # should reproduce the bank's content (the teacher's output)
                read = self.model.slow.step(z, mems, i)
                loss = F.mse_loss(read, z)
                total += loss.item()
                opt.zero_grad()
                loss.backward(retain_graph=True)
                opt.step()
                # cut the graph chain: the delta state PERSISTS (values) but
                # must not drag every prior entry's graph into the next
                # backward (audit F6: O(n^2) compute, 11.5x per-entry growth)
                mems = [m.detach() for m in mems]
            losses.append(round(total / max(1, len(bank_entries)), 6))
        return {"consolidated": len(bank_entries), "steps": n_steps,
                "loss": losses}

    def stage2_dream(self, bank_entries, n_dreams=8, top_k=4, n_random=2):
        """REM: Dreaming — generate synthetic events, score, fine-tune.

        Each dream is a perturbed version of a bank entry (novel synthesis,
        as the paper mixes random experts' knowledge). Dreams are scored by
        gradient importance, top-k selected, plus random diversity. The
        selected dreams are fine-tuned into the slow path.
        """
        if not bank_entries or self.model.slow is None:
            return {"dreamed": 0, "selected": 0}
        dev = next(self.model.parameters()).device
        # Generate dreams: perturbed bank entries (the novel synthesis)
        dreams = []
        for i in range(min(n_dreams, len(bank_entries))):
            z = bank_entries[-(i + 1)].detach().to(dev)  # newest-first replay
            if z.dim() == 1:
                z = z.unsqueeze(0)
            noise = torch.randn_like(z) * 0.1  # the random expert mixing
            dreams.append(z + noise)

        # Score by importance: how poorly the current slow path stores and
        # recalls each dream. WRITE first, then READ back — scoring a
        # read from a fresh (zero) memory graded every dream identically
        # (the old dead-signal bug).
        scores = []
        for dream in dreams:
            B = dream.shape[0]
            mems = self.model.slow.fresh_mems(B, dev, torch.float32)
            _ = self.model.slow.step(dream, mems, 0)   # write
            read = self.model.slow.step(dream, mems, 0)  # read back
            scores.append(F.mse_loss(read, dream).item())

        # Select: top-k by importance (the WORST-recalled dreams — highest
        # MSE — are the ones worth training on; the audit caught the
        # original order[:top_k] selecting the best-recalled instead) + random
        # for diversity.
        order = sorted(range(len(dreams)), key=lambda i: scores[i])
        selected = set(order[-top_k:])
        remaining = [i for i in range(len(dreams)) if i not in selected]
        if remaining and n_random > 0:
            selected.update(random.sample(remaining, min(n_random, len(remaining))))

        # Fine-tune: the selected dreams into the slow path
        opt = torch.optim.AdamW(self.model.slow.parameters(),
                                lr=self.lr_d, weight_decay=0.01)
        for i in sorted(selected):
            dream = dreams[i]
            B = dream.shape[0]
            mems = self.model.slow.fresh_mems(B, dev, torch.float32)
            # write-then-read: the delta rule's second write of the same
            # (k, v) is a near no-op, so this grades RECALL of a stored
            # dream, not output-from-empty-memory (which had a dead
            # gradient: it only taught the readout to echo the query).
            _ = self.model.slow.step(dream, mems, i)     # write
            read = self.model.slow.step(dream, mems, i)  # read back
            loss = F.mse_loss(read, dream)
            opt.zero_grad()
            loss.backward(retain_graph=True)
            opt.step()

        return {"dreamed": len(dreams), "selected": len(selected),
                "scores": [round(s, 6) for s in scores]}

    def prune(self, persistent_index, keep_fraction=0.5):
        """Synaptic pruning: clear the least-recently-used slots."""
        if persistent_index is None:
            return None
        n_keep = int(persistent_index.size * keep_fraction)
        if hasattr(persistent_index, 'age') and persistent_index.age is not None:
            recent, _ = persistent_index.age.topk(n_keep)
            mask = torch.zeros(persistent_index.size, dtype=torch.bool,
                               device=persistent_index.device)
            mask[recent] = True
            persistent_index.table[~mask] = 0
            persistent_index.seen[~mask] = 0
            if hasattr(persistent_index, 'fp'):
                persistent_index.fp[~mask] = -1
            if hasattr(persistent_index, 'age'):
                # pruned slots' ages go stale otherwise (audit F8)
                persistent_index.age[~mask] = 0
            return {"pruned": int((~mask).sum().item()), "kept": n_keep}
        return None

    def full_cycle(self, bank_entries, persistent_index=None,
                   n_consolidate_steps=5, n_dreams=8, top_k=4):
        """The complete sleep: consolidate (NREM) → dream (REM) → prune."""
        results = {}
        results["consolidation"] = self.stage1_consolidate(
            bank_entries, n_steps=n_consolidate_steps)
        results["dreaming"] = self.stage2_dream(
            bank_entries, n_dreams=n_dreams, top_k=top_k)
        if persistent_index is not None:
            results["pruning"] = self.prune(persistent_index)
        return results
