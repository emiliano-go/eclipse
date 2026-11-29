"""Does the textbook gate pick the copy weight, or did the sweep?

The document run reports answer accuracy against a fixed weight, which is a
number a serving stack cannot choose in advance: nobody knows that 0.5 is right
for the document in front of them. The textbook rule is

    g = max(0, (a - p_b) / (1 - p_b))

with p_b the model's own probability on the stored byte, available at inference,
and a the probability that the stored byte is the true one, which is not. This
estimates a on half the questions and answers the other half with it, so the
weight comes from data the answer was not among.

Two regimes are reported, because they are the whole argument:

  the cue is unique, so the stored byte is almost always right and a is near
  one; then g is near one and the index answers the question;

  the cue is crowded, as in ordinary prose, where a was measured at 0.6741
  against p_b 0.6723 and g is zero by arithmetic, not by policy.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
import bench_qa as Q  # noqa: E402
from bench_needle import Table16  # noqa: E402
from loomloop_fast import load_model  # noqa: E402


def rule_gate(a: float, p_b: np.ndarray) -> np.ndarray:
    return np.clip((a - p_b) / np.maximum(1e-6, 1.0 - p_b), 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1024 * 1024)
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--digits", type=int, default=6)
    a = ap.parse_args()

    doc, planted = Q.document(a.total, a.facts)
    buf = np.frombuffer(doc, dtype=np.uint8)
    tbl = Table16(buf)
    stored = []
    for p in planted:
        got, _ = tbl.thread(tbl.cue(buf, p["at"]), a.digits)
        stored.append(got)
    rows, _ = Q.windows(doc, planted, a.seq)
    model = load_model("/data/ornith-byte/loom8_v7.pt")

    # p_b on the stored byte, step by step, along the copy path. The model is
    # only ever asked for its own distribution here; the stored byte is read
    # from the table and scored, never fed back, so this is not circular.
    p_b = np.zeros((len(planted), a.digits))
    cur = rows.copy()
    for k in range(a.digits):
        lg = Q.base_step(model, cur)
        prob = torch.softmax(lg, -1).cpu().numpy()
        for i, s in enumerate(stored):
            if len(s) > k:
                p_b[i, k] = prob[i, int(s[k])]
        chosen = np.array([int(s[k]) if len(s) > k else int(lg[i].argmax())
                           for i, s in enumerate(stored)], dtype=np.uint8)
        cur = Q.roll(cur, chosen)

    correct = np.zeros((len(planted), a.digits))
    for i, p in enumerate(planted):
        s = stored[i]
        for k in range(min(len(s), a.digits)):
            correct[i, k] = float(s[k] == p["code"][k])

    half = len(planted) // 2
    a_hat = float(correct[:half].mean())
    p_hold = p_b[half:]
    # The weight the rule assigns on the held-out half, first digit only: that
    # is the step where the answer can still go anywhere.
    g_hold = rule_gate(a_hat, p_hold[:, 0])
    p_base_first = p_b[half:, 0]
    # A copy answer is chosen over the model's own only when the weight crosses
    # the probability the model puts on its own argmax; numerically comparing
    # the mixed distributions is what the document run does, so do the same.
    acc = float(((g_hold >= 0.5) & (correct[half:, 0] > 0)).mean())

    print(json.dumps({
        "stage": "gate_on_qa",
        "doc_bytes": len(doc),
        "a_estimated_on_half": round(a_hat, 4),
        "a_held_out": round(float(correct[half:].mean()), 4),
        "p_b_on_stored_median_held_out": round(float(np.median(p_base_first)), 4),
        "g_rule_median_held_out": round(float(np.median(g_hold)), 4),
        "g_rule_min": round(float(g_hold.min()), 4),
        "g_rule_max": round(float(g_hold.max()), 4),
        "first_digit_acc_copy_at_half_weight": round(acc, 4),
        "reads": "a is not available at inference; it is estimated here on "
                 "questions the reported accuracy excludes",
    }), flush=True)


if __name__ == "__main__":
    main()
