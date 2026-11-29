"""Does the hindsight teacher know something the student can use?

songe's gate asks one diagnostic before any training: how often does the
hindsight-teacher put more probability than the plain model on what actually
happened. If that is near zero, distillation has nothing to teach and the loop
should say so instead of pretending.

Here there are two candidate teachers and they are not equivalent.

The symbolic teacher is the index itself: the byte that followed the earlier
occurrence of this cue. It is an oracle on the 98% of long matches that
continue and confidently wrong on the rest, so its own spread is the risk, not
its accuracy.

The model teacher is the same network with the earlier continuation placed in
its context, which is what a distillable signal would have to look like: the
student has to be able to imitate it from context alone. SDFT found a 3B model
too weak in context to beat plain SFT, so at 3.1M this is the question that
decides the route.

Reported per position: probability of the true next byte under each, the
forward KL between them, and the split by whether the earlier continuation
actually agreed. Agreement is computed here for analysis only and is never a
feature.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402
from retriever import SeedIndex, candidates  # noqa: E402

PREFIX = 120
CONT = 8
MIN_BACK = 32
SAMPLE = 150
FAR = 192


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        cur.extend(int(b) for b in row)
        if any(int(b) == 257 for b in row[1:]):
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def pick(stream, want):
    """Positions with a long enough backward match at a far distance.

    Uses retriever.candidates so the floor that selects these positions is the
    same one the measured arms used; a different floor here would answer a
    different question.
    """
    idx = SeedIndex()
    out = []
    for p in range(PREFIX, len(stream) - 1 - CONT):
        cs = candidates(stream, p, idx, far=FAR, hops=0, limit=256,
                        min_back=MIN_BACK)
        if cs:
            out.append((p, cs[0]["q"], cs[0]["back"]))
        idx.add_at(stream, p)
    if len(out) > want:
        step = len(out) / want
        out = [out[int(i * step)] for i in range(want)]
    return out


def logprobs(model, rows):
    """forward_mixed returns (log-probs, hits); the base path already applies
    log_softmax, so the read position is a log-prob row, not raw logits."""
    ids = torch.tensor(rows, dtype=torch.long, device="cuda")
    with torch.no_grad():
        lp, _ = model.forward_mixed(ids, ids_cpu=ids.cpu())
    return lp[:, -1, :].float()


def main():
    stream = longest_document()
    picks = pick(stream, SAMPLE)
    print(json.dumps({"stage": "setup", "doc": len(stream), "picked": len(picks),
                      "min_back": MIN_BACK, "prefix": PREFIX, "cont": CONT}),
          flush=True)
    if not picks:
        print(json.dumps({"stage": "teacher_gain", "verdict": "no picks"}))
        return

    model = load_model("/data/ornith-byte/loom8_v7.pt")

    student_rows, teacher_rows, rows = [], [], []
    for p, q, back in picks:
        pre = stream[p - PREFIX + 1:p + 1]
        cont = stream[q + 1:q + 1 + CONT]
        student_rows.append(pre)
        teacher_rows.append(cont + pre)
        rows.append({"p": p, "q": q, "back": back, "dist": p - q,
                     "target": stream[p + 1], "cont0": cont[0]})

    lp_s = logprobs(model, student_rows)
    lp_t_model = logprobs(model, teacher_rows)

    # symbolic teacher: mixture of the base with the index's stored byte
    stored = torch.tensor([r["cont0"] for r in rows], device="cuda")
    tgt = torch.tensor([r["target"] for r in rows], device="cuda")
    k = len(rows)
    ar = torch.arange(k, device="cuda")
    p_base = lp_s.exp()
    g = 0.9
    # Properly normalised mixture: downscale the base everywhere, then add g at
    # the stored byte. Bumping the stored entry without the downscale leaves
    # mass 1 + g*p and silently reports zero cost when the lookup is wrong,
    # which is the one number this diagnostic exists to measure.
    q_sym = p_base * (1.0 - g)
    q_sym[ar, stored] += g
    lp_sym = q_sym.log()

    def stat(lp, label):
        lp_t = lp[ar, tgt]
        base_t = lp_s[ar, tgt]
        kl = (lp.exp() * (lp - lp_s)).sum(-1)
        agree = (stored == tgt)
        d = lp_t - base_t
        return {
            "teacher": label,
            "mean_logp_truth": round(float(lp_t.mean()), 4),
            "mean_delta_vs_student": round(float(d.mean()), 4),
            "teacher_gain": round(float((d > 0).float().mean()), 4),
            "mean_forward_kl": round(float(kl.mean()), 4),
            "delta_when_agree": round(float(d[agree].mean()), 4) if agree.any() else None,
            "delta_when_disagree": round(float(d[~agree].mean()), 4) if (~agree).any() else None,
            "share_agree": round(float(agree.float().mean()), 4),
        }

    base_t = lp_s[ar, tgt]
    out = {
        "stage": "teacher_gain",
        "n": k,
        "student_mean_logp_truth": round(float(base_t.mean()), 4),
        "student_ce": round(float(-base_t.mean()), 4),
        "symbolic": stat(lp_sym, "index_lookup"),
        "model": stat(lp_t_model, "continuation_in_context"),
        "reads": ("teacher_gain is the fraction of positions where the teacher "
                  "puts more probability on the true byte than the student. Near "
                  "zero means distillation has nothing to teach; the split by "
                  "agreement shows whether the gain is bought with a toxic tail."),
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
