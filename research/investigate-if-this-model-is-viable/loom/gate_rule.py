"""Price the gate you could actually ship, against the ceiling.

The mixture benchmark sweeps a constant weight, which no serving stack can use,
because nobody knows in advance that 0.30 is the right number for this text. The
gate the textbook gives is g = max(0, (a - p_b) / (1 - p_b)), where a is how often
the stored byte turns out right and p_b is the probability the model itself put
on it. p_b is available at inference; a is not, which is the whole problem, so
this estimates a on one half of the held-out positions and applies it to the
other half. That is the honest version: the reliability has to come from
somewhere other than the text being scored.

Reported for each rule: held-out CE and the change against no index at all.
"""
from __future__ import annotations

import argparse

import numpy as np

GS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)


def ce(p: np.ndarray) -> float:
    return float(-np.log(np.maximum(p, 1e-12)).mean())


def mixed(p_true, g, hit, correct):
    p = p_true.copy()
    p[hit & correct] = (1 - g[hit & correct]) * p[hit & correct] + g[hit & correct]
    p[hit & ~correct] = (1 - g[hit & ~correct]) * p[hit & ~correct]
    return p


def rule_gate(a: float, p_b: np.ndarray) -> np.ndarray:
    """The Bayes weight on the stored byte, clipped at zero and at one."""
    g = (a - p_b) / np.maximum(1e-6, 1.0 - p_b)
    return np.clip(g, 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    a = ap.parse_args()
    d = np.load(a.npz)
    p_true, p_stored = d["p_true"], d["p_stored"]
    stored, count, nxt = d["stored"], d["count"], d["nxt"]
    hit = stored >= 0
    correct = hit & (stored == nxt)

    half = len(p_true) // 2
    fit = np.zeros(len(p_true), dtype=bool)
    fit[:half] = True
    test = ~fit

    base = ce(p_true[test])
    a_fit = float(correct[fit].sum() / max(1, hit[fit].sum()))
    print("fit half: %d positions, %d hits, a=%.4f" % (fit.sum(), hit[fit].sum(), a_fit))
    print("test half: base CE %.4f over %d positions (%d hits)"
          % (base, test.sum(), hit[test].sum()))
    print()

    # Constant weights, best one chosen on the fit half and applied to the test
    # half. Picking it on the test half would be the number nobody can have.
    best = (1e9, 0.0)
    for g in GS:
        gg = np.zeros(len(p_true))
        gg[fit] = g
        ce_fit = ce(mixed(p_true, gg, hit, correct)[fit])
        if ce_fit < best[0]:
            best = (ce_fit, g)
    print("constant weight chosen on the fit half: g=%.2f" % best[1])

    rows = []
    g_const = np.full(len(p_true), best[1])
    rows.append(("constant g=%.2f from the fit half" % best[1], g_const))

    g_a = np.zeros(len(p_true))
    g_a[hit] = rule_gate(a_fit, p_stored[hit])
    rows.append(("Bayes rule with a from the fit half", g_a))

    # Reliability per repeat count, also fitted on one half only. A cue seen once
    # is a different bet from one seen ten times, and the count is free.
    g_c = np.zeros(len(p_true))
    for lo, hi in ((1, 1), (2, 3), (4, 9), (10, 10 ** 9)):
        m_fit = hit & (count >= lo) & (count <= hi) & fit
        if m_fit.sum() == 0:
            continue
        a_b = float(correct[m_fit].sum() / m_fit.sum())
        m_all = hit & (count >= lo) & (count <= hi)
        g_c[m_all] = rule_gate(a_b, p_stored[m_all])
    rows.append(("Bayes rule with a per repeat count", g_c))

    # Ceiling: the best weight inside each confidence decile, fitted on the fit
    # half and applied to the test half, so even the ceiling is out of sample.
    g_o = np.zeros(len(p_true))
    hit_idx = np.nonzero(hit)[0]
    order = hit_idx[np.argsort(p_stored[hit_idx])]
    for ch in np.array_split(order, 10):
        m_fit = np.zeros(len(p_true), dtype=bool)
        m_fit[ch] = True
        m_fit &= fit
        if m_fit.sum() == 0:
            continue
        best_dec = (1e9, 0.0)
        for g in GS:
            gg = np.zeros(len(p_true))
            gg[m_fit] = g
            c = ce(mixed(p_true, gg, hit, correct)[m_fit])
            if c < best_dec[0]:
                best_dec = (c, g)
        m_all = np.zeros(len(p_true), dtype=bool)
        m_all[ch] = True
        g_o[m_all] = best_dec[1]
    rows.append(("ceiling: best weight per confidence decile", g_o))

    print()
    print("  %-46s %8s %9s" % ("rule", "test CE", "delta"))
    for name, g in rows:
        p = mixed(p_true, g, hit, correct)
        c = ce(p[test])
        print("  %-46s %8.4f %+9.4f   (%.1f%% %s)"
              % (name, c, c - base, 100 * abs(1 - c / base),
                 "lower" if c < base else "higher"))


if __name__ == "__main__":
    main()
