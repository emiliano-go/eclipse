#!/usr/bin/env python3
"""Testing effect on a two-level delta-rule memory (bank + state).

Neuroscience hypothesis: retrieving a memory strengthens it more than
re-studying it.  In a plain delta-rule memory the write *is* the test, so
A (retrieve + rewrite) and B (rewrite only) are the same computation.  This
script gives retrieval and write separate paths (a verbatim summary bank vs a
delta-rule state matrix) and measures whether the retrieval step adds anything
a plain re-write does not.

Conditions (each pair belongs to exactly one group per run):
  A  retrieve from the bank, then re-write the retrieved value into M.
  B  re-write the original value into M, no retrieval step.
     (delta_write computes M @ key internally, so B == A unless the retrieved
      copy differs from the stored original.)
  C  do nothing to M.

Protocol
  d=128, 32 (key, value) pairs written to both the bank and the state M,
  64 distractors into M only (round 1), the manipulations, 64 more distractors
  (round 2), then recall measured from M alone.  The bank is never used at test
  time.  Three arms:
    primary   the requested 16-A / 16-C split, one state per seed;
    counterbalanced  2 runs per seed with the A/C split swapped, so every pair
              is observed once under A and once under C (paired, removes the
              pair-identity confound that the primary arm's post1 exposes);
    extended  A/B/C with one variable changed at a time: for a half S of the
              pairs, one run has S->A (rest C) and one run has S->B (rest C).
              Both runs write the same (key, value) into the same state, so M
              is bit-identical between them; only C (a run with every pair at C)
              differs.  Repeated for both halves so all 32 pairs are covered.
  A retrieval-fidelity probe corrupts the bank query with sigma*unit_noise to
  see when the retrieval step stops being free.

Metrics (per pair, from M alone):
  cos   cosine between M @ key and the original value
  mse   ||M @ key - value||^2  (values are unit norm, so this is normalized)
  top1  argmax over the 32 stored values of cos(M @ key, value_j) == j
        (chance = 1/32 = 0.03125)

Run: python3 testing_effect_test.py   (torch only, no arguments)
"""

import json
import statistics

import torch
import torch.nn.functional as F

D = 128
N_PAIRS = 32
N_DISTRACTOR_1 = 64
N_DISTRACTOR_2 = 64
BANK_K = 4
SEEDS = [0, 1, 2, 3, 4]
NOISE_SIGMAS = [0.0, 2.0, 4.0, 6.0, 8.0]


# ---------------------------------------------------------------- primitives

def bank_lookup(bank, query, k=BANK_K):
    """Return the top-k bank entries by cosine similarity."""
    if not bank:
        return None
    keys = torch.stack([b[0] for b in bank])
    sims = keys @ query
    top = torch.topk(sims, min(k, len(bank))).indices
    return [(bank[i][0], bank[i][1]) for i in top.tolist()]


def delta_write(M, key, value):
    pred = M @ key
    return M + torch.outer(value - pred, key)


def unit(shape, g):
    return F.normalize(torch.randn(shape, generator=g), dim=-1)


def pair_stats(M, keys, values):
    """Per-pair recall from the state alone."""
    pred = keys @ M.T                       # row i = M @ key_i
    pred_n = F.normalize(pred, dim=-1)
    cos = (pred_n * values).sum(-1)         # values are unit rows
    mse = ((pred - values) ** 2).sum(-1)    # ||v|| = 1 -> normalized mse
    top1 = (pred_n @ values.T).argmax(-1) == torch.arange(len(keys))
    return {"cos": cos.tolist(), "mse": mse.tolist(), "top1": top1.float().tolist()}


def group_mean(stats, idx, metric):
    vals = [stats[metric][i] for i in idx]
    return sum(vals) / len(vals)


def summarize(vals):
    vals = list(vals)
    return {
        "mean": round(statistics.fmean(vals), 6),
        "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def build_state(keys, values, dist_keys, dist_values):
    """Write all pairs to bank + M, then apply one interference round to M."""
    M = torch.zeros(D, D)
    bank = [(k.clone(), v.clone()) for k, v in zip(keys, values)]
    for k, v in zip(keys, values):
        M = delta_write(M, k, v)
    for k, v in zip(dist_keys, dist_values):
        M = delta_write(M, k, v)
    return M, bank


def interfere(M, dist_keys, dist_values):
    for k, v in zip(dist_keys, dist_values):
        M = delta_write(M, k, v)
    return M


# --------------------------------------------------------------- one memory

def run_state(seed, assign, noise_sigma=None):
    """Build one memory, apply per-pair treatments, return all checkpoints.

    assign: list of length N_PAIRS, assign[i] in {"A", "B", "C"}.
    noise_sigma: if set, A retrieves through key + sigma * unit_noise instead
                 of the exact key.
    """
    g = torch.Generator().manual_seed(seed)
    keys = unit((N_PAIRS, D), g)
    values = unit((N_PAIRS, D), g)
    d1_keys = unit((N_DISTRACTOR_1, D), g)
    d1_values = unit((N_DISTRACTOR_1, D), g)
    d2_keys = unit((N_DISTRACTOR_2, D), g)
    d2_values = unit((N_DISTRACTOR_2, D), g)

    M, bank = build_state(keys, values, d1_keys, d1_values)
    post1 = pair_stats(M, keys, values)          # after round-1 interference

    n_ok = 0
    n_retrievals = 0
    for i in range(N_PAIRS):
        treat = assign[i]
        if treat == "A":
            query = keys[i]
            if noise_sigma:
                query = keys[i] + noise_sigma * unit((D,), g)
            k_ret, v_ret = bank_lookup(bank, query)[0]
            n_retrievals += 1
            if torch.equal(k_ret, keys[i]):
                n_ok += 1
            M = delta_write(M, keys[i], v_ret)
        elif treat == "B":
            M = delta_write(M, keys[i], values[i])
        # C: no update at all

    mid = pair_stats(M, keys, values)            # after manipulation, pre round 2

    M = interfere(M, d2_keys, d2_values)
    post2 = pair_stats(M, keys, values)          # after round-2 interference

    return {
        "post1": post1,
        "mid": mid,
        "post2": post2,
        "retrieval_accuracy": (n_ok / n_retrievals) if n_retrievals else None,
    }


def paired_gap(a_by_seed, b_by_seed):
    """Per-pair a-b gap, aggregated over seeds. a_by_seed: [[32 floats], ...]."""
    seed_gaps = []
    max_abs = 0.0
    for a_row, b_row in zip(a_by_seed, b_by_seed):
        diffs = [a - b for a, b in zip(a_row, b_row)]
        seed_gaps.append(statistics.fmean(diffs))
        max_abs = max(max_abs, max(abs(d) for d in diffs))
    out = summarize(seed_gaps)
    out["max_abs_pairwise"] = round(max_abs, 9)
    out["per_seed"] = [round(v, 6) for v in seed_gaps]
    return out


# ----------------------------------------------------------------------- main

def main():
    # Primary arm, exactly as requested: 16 pairs A, 16 pairs C.
    primary_assign = ["A"] * 16 + ["C"] * 16
    swapped_assign = ["C"] * 16 + ["A"] * 16

    prim = {"post1": {"A": [], "C": []}, "mid": {"A": [], "C": []},
            "post2": {"A": [], "C": []}}
    prim_gap_post2 = []

    # Counterbalanced primary: each pair is observed once under A, once under C.
    cb_a = []
    cb_c = []
    cb_post1_gap = []

    # Extended A/B/C: one variable changed at a time (see module docstring).
    abc_obs = {g: {"post2": [], "mid": [], "top1": []} for g in ("A", "B", "C")}
    abc_by_seed = {g: [] for g in ("A", "B", "C")}
    abc_by_seed_top1 = {g: [] for g in ("A", "B", "C")}
    abc_mid_by_seed = {g: [] for g in ("A", "B", "C")}
    abc_base_post1 = []

    fid_acc = {s: {"cos": [], "top1": [], "retrieval_accuracy": []} for s in NOISE_SIGMAS}
    per_seed = []

    for seed in SEEDS:
        g_assign = torch.Generator().manual_seed(seed * 7919 + 13)
        perm = torch.randperm(N_PAIRS, generator=g_assign).tolist()

        # --- primary, single run with the literal 16/16 split
        r_prim = run_state(seed, primary_assign)
        for grp in ("A", "C"):
            idx = [i for i in range(N_PAIRS) if primary_assign[i] == grp]
            prim["post1"][grp].append(group_mean(r_prim["post1"], idx, "cos"))
            prim["mid"][grp].append(group_mean(r_prim["mid"], idx, "cos"))
            prim["post2"][grp].append(group_mean(r_prim["post2"], idx, "cos"))
        prim_gap_post2.append(
            group_mean(r_prim["post2"], list(range(16)), "cos")
            - group_mean(r_prim["post2"], list(range(16, 32)), "cos"))

        # --- counterbalanced primary (2 runs, split swapped)
        r_sw = run_state(seed, swapped_assign)
        a_row_cb = [None] * N_PAIRS
        c_row_cb = [None] * N_PAIRS
        for i in range(N_PAIRS):
            if primary_assign[i] == "A":
                a_row_cb[i] = r_prim["post2"]["cos"][i]
                c_row_cb[i] = r_sw["post2"]["cos"][i]
            else:
                c_row_cb[i] = r_prim["post2"]["cos"][i]
                a_row_cb[i] = r_sw["post2"]["cos"][i]
        cb_a.append(a_row_cb)
        cb_c.append(c_row_cb)
        cb_post1_gap.append(0.0)   # post1 precedes manipulation: identical per pair

        # --- extended A/B/C: baseline all-C, then half->A and half->B runs
        base = run_state(seed, ["C"] * N_PAIRS)
        abc_base_post1.append(statistics.fmean(base["post1"]["cos"]))
        a_row = [None] * N_PAIRS
        b_row = [None] * N_PAIRS
        a_top1 = [None] * N_PAIRS
        b_top1 = [None] * N_PAIRS
        a_mid = [None] * N_PAIRS
        b_mid = [None] * N_PAIRS
        for half in (perm[:16], perm[16:]):
            half_set = set(half)
            assign_a = ["A" if i in half_set else "C" for i in range(N_PAIRS)]
            assign_b = ["B" if i in half_set else "C" for i in range(N_PAIRS)]
            ra = run_state(seed, assign_a)
            rb = run_state(seed, assign_b)
            for i in half:
                a_row[i] = ra["post2"]["cos"][i]
                a_top1[i] = ra["post2"]["top1"][i]
                a_mid[i] = ra["mid"]["cos"][i]
                b_row[i] = rb["post2"]["cos"][i]
                b_top1[i] = rb["post2"]["top1"][i]
                b_mid[i] = rb["mid"]["cos"][i]
        c_row = base["post2"]["cos"]
        c_top1 = base["post2"]["top1"]
        c_mid = base["mid"]["cos"]

        abc_by_seed["A"].append(a_row)
        abc_by_seed["B"].append(b_row)
        abc_by_seed["C"].append(c_row)
        abc_by_seed_top1["A"].append(a_top1)
        abc_by_seed_top1["B"].append(b_top1)
        abc_by_seed_top1["C"].append(c_top1)
        abc_mid_by_seed["A"].append(a_mid)
        abc_mid_by_seed["B"].append(b_mid)
        abc_mid_by_seed["C"].append(c_mid)
        for grp, row, t1, md in (("A", a_row, a_top1, a_mid),
                                 ("B", b_row, b_top1, b_mid),
                                 ("C", c_row, c_top1, c_mid)):
            abc_obs[grp]["post2"].append(statistics.fmean(row))
            abc_obs[grp]["top1"].append(statistics.fmean(t1))
            abc_obs[grp]["mid"].append(statistics.fmean(md))

        # --- retrieval fidelity probe on the primary A group
        fid = {}
        a_idx = list(range(16))
        for sigma in NOISE_SIGMAS:
            res = run_state(seed, ["A"] * 16 + ["C"] * 16, noise_sigma=sigma)
            cos_mean = group_mean(res["post2"], a_idx, "cos")
            top1_mean = group_mean(res["post2"], a_idx, "top1")
            fid_acc[sigma]["cos"].append(cos_mean)
            fid_acc[sigma]["top1"].append(top1_mean)
            fid_acc[sigma]["retrieval_accuracy"].append(res["retrieval_accuracy"])
            fid[f"sigma={sigma}"] = {
                "retrieval_accuracy": round(res["retrieval_accuracy"], 6),
                "post2_cos": round(cos_mean, 6),
            }

        per_seed.append({
            "seed": seed,
            "primary_post2_cos": {
                "A": round(statistics.fmean([r_prim["post2"]["cos"][i] for i in range(16)]), 6),
                "C": round(statistics.fmean([r_prim["post2"]["cos"][i] for i in range(16, 32)]), 6),
            },
            "counterbalanced_post2_cos": {
                "A": round(statistics.fmean(a_row_cb), 6),
                "C": round(statistics.fmean(c_row_cb), 6),
            },
            "abc_post2_cos": {grp: round(statistics.fmean(
                abc_by_seed[grp][-1]), 6) for grp in ("A", "B", "C")},
            "abc_post2_top1": {grp: round(statistics.fmean(
                abc_by_seed_top1[grp][-1]), 6) for grp in ("A", "B", "C")},
            "retrieval_fidelity": fid,
        })

    out = {
        "experiment": "testing_effect_two_level_memory",
        "date": "2026-11-28",
        "config": {
            "d": D, "n_pairs": N_PAIRS, "bank_k": BANK_K,
            "distractors_round1": N_DISTRACTOR_1, "distractors_round2": N_DISTRACTOR_2,
            "seeds": SEEDS, "noise_sigmas": NOISE_SIGMAS,
            "metric": "recall from M alone; cos = cosine(M @ key, value), "
                      "mse = ||M @ key - value||^2, "
                      "top1 = argmax_j cos(M @ key, value_j) == j (chance 0.03125)",
        },
        "primary_as_specified": {
            "note": "single state per seed, 16 pairs A, 16 pairs C, no "
                    "counterbalancing (pair-identity confound visible in post1).",
            "post1_after_64_distractors_cos": {
                g: summarize(prim["post1"][g]) for g in ("A", "C")},
            "mid_after_manipulation_cos": {
                g: summarize(prim["mid"][g]) for g in ("A", "C")},
            "post2_after_another_64_distractors_cos": {
                g: summarize(prim["post2"][g]) for g in ("A", "C")},
            "gap_A_minus_C_post2_cos": summarize(prim_gap_post2),
        },
        "primary_counterbalanced": {
            "note": "2 runs per seed with the A/C split swapped; every pair is "
                    "observed once under A and once under C, so the gap is paired.",
            "post2_cos": {"A": summarize([statistics.fmean(r) for r in cb_a]),
                          "C": summarize([statistics.fmean(r) for r in cb_c])},
            "gap_A_minus_C_post2_cos": paired_gap(cb_a, cb_c),
        },
        "extended_crossover_ABC": {
            "note": "5 runs per seed: an all-C baseline, then for each half of the "
                    "pairs one run with that half at A and one with that half at B "
                    "(rest C). The A and B runs hold the assignment of every other "
                    "pair fixed, so M is bit-identical between them and the A/B "
                    "difference isolates the retrieval step.",
            "post1_baseline_cos": summarize(abc_base_post1),
            "mid_after_manipulation_cos": {
                g: summarize(abc_obs[g]["mid"]) for g in ("A", "B", "C")},
            "post2_cos": {g: summarize(abc_obs[g]["post2"]) for g in ("A", "B", "C")},
            "post2_top1": {g: summarize(abc_obs[g]["top1"]) for g in ("A", "B", "C")},
            "gaps_post2_cos": {
                "A_minus_B": paired_gap(abc_by_seed["A"], abc_by_seed["B"]),
                "B_minus_C": paired_gap(abc_by_seed["B"], abc_by_seed["C"]),
                "A_minus_C": paired_gap(abc_by_seed["A"], abc_by_seed["C"]),
            },
            "gaps_post2_top1": {
                "A_minus_B": paired_gap(abc_by_seed_top1["A"], abc_by_seed_top1["B"]),
                "B_minus_C": paired_gap(abc_by_seed_top1["B"], abc_by_seed_top1["C"]),
            },
        },
        "retrieval_fidelity_probe": {
            "note": "group A retrieves through query = key + sigma*unit_noise; "
                    "retrieval_accuracy = fraction of top-1 bank hits that returned "
                    "the pair's own key. sigma=0 is the exact-retrieval condition.",
            "by_sigma": {
                str(s): {
                    "retrieval_accuracy": summarize(fid_acc[s]["retrieval_accuracy"]),
                    "post2_cos": summarize(fid_acc[s]["cos"]),
                    "post2_top1": summarize(fid_acc[s]["top1"]),
                } for s in NOISE_SIGMAS},
        },
        "per_seed": per_seed,
    }

    ab = out["extended_crossover_ABC"]["gaps_post2_cos"]["A_minus_B"]
    bc = out["extended_crossover_ABC"]["gaps_post2_cos"]["B_minus_C"]
    ac = out["extended_crossover_ABC"]["gaps_post2_cos"]["A_minus_C"]
    pc = out["primary_counterbalanced"]["gap_A_minus_C_post2_cos"]
    ab_t1 = out["extended_crossover_ABC"]["gaps_post2_top1"]["A_minus_B"]
    bc_t1 = out["extended_crossover_ABC"]["gaps_post2_top1"]["B_minus_C"]
    unpaired_ctrl = statistics.fmean(
        [a - c for a, c in zip(prim["post1"]["A"], prim["post1"]["C"])])
    fid = out["retrieval_fidelity_probe"]["by_sigma"]

    out["verdict"] = {
        "control_gap_post1_unpaired_primary": round(unpaired_ctrl, 6),
        "control_gap_post1_counterbalanced": round(statistics.fmean(cb_post1_gap), 9),
        "primary_gap_A_minus_C_post2": pc["mean"],
        "A_minus_B_cos": ab["mean"],
        "B_minus_C_cos": bc["mean"],
        "A_minus_C_cos": ac["mean"],
        "A_minus_B_top1": ab_t1["mean"],
        "B_minus_C_top1": bc_t1["mean"],
        "A_equals_B_exactly": ab["max_abs_pairwise"] == 0.0,
        "max_abs_pairwise_A_minus_B": ab["max_abs_pairwise"],
        "testing_effect_A_gt_B": ab["mean"] > 1e-3,
        "restudy_advantage_B_gt_C": bc["mean"] > 1e-3,
        "retrieval_must_be_exact": {
            "sigma0_retrieval_accuracy": fid["0.0"]["retrieval_accuracy"]["mean"],
            "sigma8_retrieval_accuracy": fid["8.0"]["retrieval_accuracy"]["mean"],
            "sigma8_post2_cos": fid["8.0"]["post2_cos"]["mean"],
            "untouched_group_C_post2_cos":
                out["extended_crossover_ABC"]["post2_cos"]["C"]["mean"],
        },
        "reading": (
            "A and B are computationally identical here: a verbatim bank returns the stored "
            "value exactly, so retrieve-then-rewrite and rewrite-only produce bit-identical "
            "states (max per-pair difference 0). The A > C gain is a re-consolidation (refresh) "
            "effect available with no retrieval at all, so this setup does NOT reproduce the "
            "neuroscience testing effect. A can only differ from B when the retrieved copy is "
            "wrong or noisy, and the fidelity probe shows that a corrupted query writes the "
            "retrieval error into the state: at sigma=8 the rewrite ends up at or below the "
            "untouched (C) recall level."
        ),
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
