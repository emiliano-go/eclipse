"""Decision guard: bootstrap CIs, clustered resampling, significance-gated
health checks, a drift axis, and a clip on the distillation objective.

The previous guard used lower1 = mean - std/sqrt(n) over 32 windows treated as
independent. Two things that gets wrong. With a heavy tail the normal bound is
optimistic. And windows from one document are not independent, so the effective
sample size is smaller than n and the interval is too tight in the wrong way.

Taken from sous-labs/songe (sleep/gate.py, backends/objective.py):
  1. resample 2000 times and take the lower endpoint of a two-sided interval
  2. resample CLUSTERS (their conversations, our source documents), not rows
  3. health checks veto only a SIGNIFICANT worsening, never a point estimate
  4. a drift axis independent of the target metric
And from their objective: clip each vocabulary entry's forward-KL contribution,
because one low-probability token can otherwise dominate the gradient -- a
credible mechanism for the single-document regression we measured.

Sign convention: a delta is before - after, so POSITIVE means improvement.
For cross-entropy, lower is better, so improvement is positive.
"""

import math

import numpy as np

BOOTSTRAPS = 2000
CONFIDENCE = 0.95
SEED = 7613


class Decision:
    __slots__ = ("keep", "reason", "change", "lower", "worst_doc", "drift")

    def __init__(self, keep, reason, change=float("nan"), lower=float("nan"),
                 worst_doc=float("nan"), drift=float("nan")):
        self.keep = keep
        self.reason = reason
        self.change = change
        self.lower = lower
        self.worst_doc = worst_doc
        self.drift = drift

    def as_dict(self):
        def num(x):
            # An early return leaves these NaN. Bare NaN is not JSON per
            # RFC 8259: Python and jq tolerate it, JSON.parse throws.
            x = float(x)
            return round(x, 6) if math.isfinite(x) else None

        return {"keep": self.keep, "reason": self.reason,
                "change": num(self.change), "lower": num(self.lower),
                "worst_doc": num(self.worst_doc), "drift": num(self.drift)}


def bootstrap_lower(gains, bootstraps=BOOTSTRAPS, confidence=CONFIDENCE, seed=SEED):
    """Lower endpoint of a two-sided confidence interval on the mean of gains."""
    g = np.asarray(gains, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(g)
    draws = np.sort(g[rng.integers(0, n, size=(bootstraps, n))].mean(axis=1))
    return float(draws[int((1.0 - confidence) / 2.0 * bootstraps)])


def decide(deltas_by_doc, drift_by_doc=None, *, min_docs=8,
           bootstraps=BOOTSTRAPS, confidence=CONFIDENCE, seed=SEED,
           drift_limit=0.02):
    """deltas_by_doc: {cluster_id: [delta, ...]}. Returns a Decision."""
    if len(deltas_by_doc) < min_docs:
        return Decision(False, "waiting for independent held-out documents")

    rows = [v for vs in deltas_by_doc.values() for v in vs]
    if not rows or not all(math.isfinite(float(x)) for x in rows):
        return Decision(False, "non-finite delta")

    gains = [float(np.mean(v)) for v in deltas_by_doc.values()]
    change = float(np.mean(gains))
    lower = bootstrap_lower(gains, bootstraps, confidence, seed)
    worst_doc = float(min(gains))

    drift = float("nan")
    if drift_by_doc:
        # drift is a COST: positive means the health metric got worse. Veto a
        # raise beyond the limit only when it is significant across clusters.
        per_cluster = [float(np.mean(v)) for v in drift_by_doc.values()]
        if not all(math.isfinite(x) for x in per_cluster):
            return Decision(False, "non-finite drift", change, lower, worst_doc)
        drift = float(np.mean(per_cluster))
        if drift > drift_limit and bootstrap_lower(
                per_cluster, bootstraps, confidence, seed) > 0:
            return Decision(False, "drift raised significantly", change, lower,
                            worst_doc, drift)

    if lower <= 0.0:
        return Decision(False, "improvement does not clear bootstrap noise",
                        change, lower, worst_doc, drift)

    return Decision(True, "held-out improvement cleared every check",
                    change, lower, worst_doc, drift)


def clipped_forward_kl(logp_student, logp_teacher, clip=0.5, reduction="mean"):
    """sum_v min(p_t * (log p_t - log p_s), clip).

    Unclipped forward KL lets a single rare token dominate, since the term is
    p_t * log-ratio and the ratio can be enormous where p_s is tiny.
    """
    import torch
    t = logp_teacher.detach()
    terms = t.exp() * (t - logp_student)
    if clip and clip > 0:
        terms = torch.clamp(terms, max=clip)
    v = terms.sum(-1)
    return v.mean() if reduction == "mean" else v


def _selftest():
    ok = 0
    bad = 0

    def check(name, cond):
        nonlocal ok, bad
        if cond:
            ok += 1
            print("PASS " + name)
        else:
            bad += 1
            print("FAIL " + name)

    rng = np.random.default_rng(0)

    noise = {f"d{i}": [float(rng.normal(0.0, 0.01))] for i in range(32)}
    d = decide(noise)
    check("pure noise never keeps", not d.keep and d.lower < 0)

    good = {f"d{i}": [0.01 + float(rng.normal(0.0, 0.002))] for i in range(32)}
    d = decide(good)
    check("consistent gain keeps", d.keep and d.lower > 0)

    # the songe lesson: one cluster with many rows must not manufacture power
    skewed = {"big": [0.05] * 20, "a": [-0.01], "b": [-0.01], "c": [-0.01],
              "e": [-0.01], "f": [-0.01], "g": [-0.01], "h": [-0.01]}
    d = decide(skewed)
    naive = np.mean([0.05] * 20 + [-0.01] * 7)
    check("clustering deflates a one-document effect",
          naive > 0 and not d.keep)

    # one real regression among many small gains must not veto
    tail = {f"d{i}": [0.012] for i in range(31)}
    tail["bad"] = [-0.05]
    d = decide(tail)
    check("single regression does not veto a real gain", d.keep)

    # but a consistent regression across documents must veto
    wide = {f"d{i}": [-0.02] for i in range(32)}
    d = decide(wide)
    check("consistent regression is rejected", not d.keep)

    check("too few documents is refused",
          not decide({"a": [0.5], "b": [0.5]}).keep)

    check("non-finite is refused",
          not decide({f"d{i}": [float("nan")] for i in range(12)}).keep)

    hist = {f"d{i}": [0.04] for i in range(32)}
    check("significant drift vetoes",
          not decide({f"d{i}": [0.01] for i in range(32)},
                     drift_by_doc=hist, drift_limit=0.02).keep)
    check("small drift does not veto",
          decide({f"d{i}": [0.01] for i in range(32)},
                 drift_by_doc={f"d{i}": [0.001] for i in range(32)},
                 drift_limit=0.02).keep)

    import torch
    logp_s = torch.log(torch.tensor([[0.5, 1e-30]]))
    logp_t = torch.log(torch.tensor([[0.5, 0.5]]))
    raw_terms = logp_t.exp() * (logp_t - logp_s)
    got = clipped_forward_kl(logp_s, logp_t, clip=0.5, reduction="none")[0]
    check("kl clip bounds each entry, not the sum",
          float(raw_terms.max()) > 10
          and float(got) < float(raw_terms.sum())
          and float(got) <= 0.5 + 1e-6)

    print("RESULT %d passed %d failed" % (ok, bad))
    return bad == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
