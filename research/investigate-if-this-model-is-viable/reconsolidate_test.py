"""Read-triggered write (memory reconsolidation) on a delta-rule memory.

HYPOTHESIS (neuroscience)
------------------------
In the brain a retrieved memory becomes labile for a brief window before it
is re-stabilized, so a READ can trigger a WRITE.  Computational claim under
test: re-writing a trace with its ORIGINAL value during that window refreshes
the trace and protects it against subsequent interference, so retrieved
memories end up more accurate than memories that were never retrieved.

OPERATION TESTED (exactly this, nothing else)
---------------------------------------------
    # read
    retrieved = M @ key
    # reconsolidate: restabilize with the ORIGINAL value, not with `retrieved`.
    # (Rewriting with `retrieved` is a mathematical no-op: pred == retrieved
    #  gives a zero update.  That is why the original value is used, and the
    #  no-op case is kept below as an implementation-fidelity control.)
    M = delta_write(M, key, original_value)

    def delta_write(M, key, value):
        pred = M @ key
        return M + torch.outer(value - pred, key)

DESIGN (the specified experiment)
---------------------------------
    d = 128, one delta-rule matrix M (d x d)
    64 original key-value pairs written, then 64 distractors (interference),
    half of the originals retrieved+reconsolidated, 64 more distractors,
    then recall is compared: reconsolidated half vs not-reconsolidated half.
    Five seeds (0..4).

METRIC NOTE
-----------
The spec loads 192 writes into a 128x128 matrix, which is above capacity, so
hard accuracy (rel_err < 0.5) is identically 0 for every arm and cannot
discriminate.  The informative metric at this load is the continuous relative
reconstruction error

    rel_err = ||M @ k - v|| / ||v||

reported together with hard accuracy at several thresholds and a capacity
sweep where accuracy is non-degenerate.  A negative delta in rel_err, or a
positive delta in accuracy, means reconsolidation helps.

NEGATIVE CONTROLS
-----------------
Reconsolidating 32 keys is 32 extra rank-1 writes into the SHARED matrix, so
the "not retrieved" half is not a pure no-treatment arm: it is exposed to
collateral perturbation.  A no-reconsolidation control run (identical data,
identical distractors, reconsolidation skipped) separates refresh benefit
from collateral damage.

Runs standalone on CPU in a few seconds.  Prints one JSON object.
"""

import json
import math

import torch

D = 128
N_PAIRS = 64
N_DISTRACT = 64
SEEDS = (0, 1, 2, 3, 4)
THRESHOLDS = (0.1, 0.25, 0.5, 1.0)


# ----------------------------------------------------------------------------
# core delta rule
# ----------------------------------------------------------------------------

def make_pairs(n, d, g):
    """Random unit keys, tanh-squashed values (the LOOM convention)."""
    raw = torch.randn(n, d, generator=g)
    keys = raw / raw.norm(dim=-1, keepdim=True)
    values = torch.tanh(torch.randn(n, d, generator=g) * 1.5)
    return keys, values


def delta_write(M, key, value):
    """M' = M + (value - M @ key) @ key^T, key already unit-normalized."""
    pred = M @ key
    return M + torch.outer(value - pred, key)


def measure(M, keys, values):
    """Per-pair (relative error, cosine) of the read M @ key against value."""
    preds = keys @ M.T                                  # (n, d)
    err = (preds - values).norm(dim=-1) / values.norm(dim=-1)
    cos = (preds * values).sum(-1) / (preds.norm(dim=-1) * values.norm(dim=-1) + 1e-12)
    return err, cos


def summarize(err, cos):
    out = {
        "rel_err_mean": round(err.mean().item(), 4),
        "rel_err_median": round(err.median().item(), 4),
        "cos_mean": round(cos.mean().item(), 4),
    }
    for t in THRESHOLDS:
        out[f"acc@{t}"] = round((err < t).float().mean().item(), 4)
    return out


def seed_data(seed):
    """All randomness for one seed, generated once and shared by every arm."""
    g = torch.Generator().manual_seed(seed)
    orig_k, orig_v = make_pairs(N_PAIRS, D, g)
    d1_k, d1_v = make_pairs(N_DISTRACT, D, g)
    d2_k, d2_v = make_pairs(N_DISTRACT, D, g)
    perm = torch.randperm(N_PAIRS, generator=g)
    return {
        "orig_k": orig_k, "orig_v": orig_v,
        "d1_k": d1_k, "d1_v": d1_v,
        "d2_k": d2_k, "d2_v": d2_v,
        "ret": perm[: N_PAIRS // 2],          # reconsolidated half
        "non": perm[N_PAIRS // 2:],           # untouched half
    }


def write_batch(M, keys, values):
    for i in range(len(keys)):
        M = delta_write(M, keys[i], values[i])
    return M


# ----------------------------------------------------------------------------
# arms
# ----------------------------------------------------------------------------

def run_primary(seed):
    """The specified experiment, plus the no-reconsolidation counterfactual."""
    s = seed_data(seed)
    ok, ov = s["orig_k"], s["orig_v"]
    ret, non = s["ret"], s["non"]

    # --- shared prefix: write originals, then the first distractor batch
    M = torch.zeros(D, D)
    M = write_batch(M, ok, ov)
    M = write_batch(M, s["d1_k"], s["d1_v"])
    M_before_recon = M.clone()
    pre_ret, pre_cos_ret = measure(M, ok[ret], ov[ret])
    pre_non, pre_cos_non = measure(M, ok[non], ov[non])

    # --- TREATMENT: read, then restabilize with the ORIGINAL value
    M_recon = M.clone()
    for i in ret.tolist():
        M_recon = delta_write(M_recon, ok[i], ov[i])
    post_ret, post_cos_ret = measure(M_recon, ok[ret], ov[ret])
    post_non, post_cos_non = measure(M_recon, ok[non], ov[non])

    # --- second distractor batch, identical for treatment and control
    M_recon = write_batch(M_recon, s["d2_k"], s["d2_v"])
    rec_ret, rec_cos_ret = measure(M_recon, ok[ret], ov[ret])
    rec_non, rec_cos_non = measure(M_recon, ok[non], ov[non])

    # --- CONTROL: no reconsolidation, same distractors
    M_ctrl = write_batch(M_before_recon.clone(), s["d2_k"], s["d2_v"])
    ctl_ret, ctl_cos_ret = measure(M_ctrl, ok[ret], ov[ret])
    ctl_non, ctl_cos_non = measure(M_ctrl, ok[non], ov[non])

    # --- NO-OP FIDELITY CHECK: rewrite with the RETRIEVED value.
    # pred == retrieved, so the update must be exactly zero.
    M_noop = M_before_recon.clone()
    for i in ret.tolist():
        M_noop = delta_write(M_noop, ok[i], M_noop @ ok[i])

    return {
        "seed": seed,
        "before_reconsolidation": {
            "reconsolidated": summarize(pre_ret, pre_cos_ret),
            "not_reconsolidated": summarize(pre_non, pre_cos_non),
        },
        "after_reconsolidation": {
            "reconsolidated": summarize(post_ret, post_cos_ret),
            "not_reconsolidated": summarize(post_non, post_cos_non),
        },
        "final_after_second_interference": {
            "reconsolidated": summarize(rec_ret, rec_cos_ret),
            "not_reconsolidated": summarize(rec_non, rec_cos_non),
        },
        "control_no_reconsolidation": {
            "reconsolidated_half": summarize(ctl_ret, ctl_cos_ret),
            "not_reconsolidated_half": summarize(ctl_non, ctl_cos_non),
        },
        "noop_rewrite_bitwise_identical": bool(torch.equal(M_noop, M_before_recon)),
        "delta_rel_err": round((rec_non.mean() - rec_ret.mean()).item(), 4),
        "delta_acc@0.5": round(
            ((rec_ret < 0.5).float().mean() - (rec_non < 0.5).float().mean()).item(), 4
        ),
        # paired with the control: refresh benefit net of collateral damage
        "delta_rel_err_vs_control": round((ctl_ret.mean() - rec_ret.mean()).item(), 4),
        # how much the bystanders were damaged by the 32 extra writes
        "collateral_rel_err": round((rec_non.mean() - ctl_non.mean()).item(), 4),
    }


def load_sweep(seed):
    """Capacity sweep: where hard accuracy is non-degenerate, does the
    reconsolidation delta hold?  Same protocol at every load (n originals,
    n distractors per batch)."""
    rows = []
    for n in (8, 16, 32, 64):
        g = torch.Generator().manual_seed(seed)
        ok, ov = make_pairs(n, D, g)
        d1_k, d1_v = make_pairs(n, D, g)
        d2_k, d2_v = make_pairs(n, D, g)
        perm = torch.randperm(n, generator=g)
        half = n // 2
        ret, non = perm[:half], perm[half:]

        M = write_batch(torch.zeros(D, D), ok, ov)
        M = write_batch(M, d1_k, d1_v)
        M0 = M.clone()
        for i in ret.tolist():
            M = delta_write(M, ok[i], ov[i])
        M = write_batch(M, d2_k, d2_v)
        e_ret, _ = measure(M, ok[ret], ov[ret])
        e_non, _ = measure(M, ok[non], ov[non])

        Mc = write_batch(M0.clone(), d2_k, d2_v)
        ec_ret, _ = measure(Mc, ok[ret], ov[ret])

        rows.append({
            "n_pairs": n,
            "reconsolidated_rel_err": round(e_ret.mean().item(), 4),
            "not_reconsolidated_rel_err": round(e_non.mean().item(), 4),
            "delta_rel_err": round((e_non.mean() - e_ret.mean()).item(), 4),
            "reconsolidated_acc@0.5": round((e_ret < 0.5).float().mean().item(), 4),
            "not_reconsolidated_acc@0.5": round((e_non < 0.5).float().mean().item(), 4),
            "control_acc@0.5": round((ec_ret < 0.5).float().mean().item(), 4),
        })
    return rows


def decay_sweep(seed):
    """Extra distractor batches after reconsolidation: is the refresh
    durable, or only recency?"""
    rows = []
    for extra in (0, 1, 2, 3, 4):
        s = seed_data(seed)
        ok, ov, ret, non = s["orig_k"], s["orig_v"], s["ret"], s["non"]
        M = write_batch(torch.zeros(D, D), ok, ov)
        M = write_batch(M, s["d1_k"], s["d1_v"])
        for i in ret.tolist():
            M = delta_write(M, ok[i], ov[i])
        M = write_batch(M, s["d2_k"], s["d2_v"])
        g = torch.Generator().manual_seed(10_000 + seed)
        for _ in range(extra):
            ek, ev = make_pairs(N_DISTRACT, D, g)
            M = write_batch(M, ek, ev)
        e_ret, _ = measure(M, ok[ret], ov[ret])
        e_non, _ = measure(M, ok[non], ov[non])
        rows.append({
            "distractor_batches_after_reconsolidation": 1 + extra,
            "reconsolidated_rel_err": round(e_ret.mean().item(), 4),
            "not_reconsolidated_rel_err": round(e_non.mean().item(), 4),
            "delta_rel_err": round((e_non.mean() - e_ret.mean()).item(), 4),
        })
    return rows


def noisy_restabilization(seed):
    """The labile window also permits MODIFICATION.  If the restabilized
    value is corrupted by noise, does the refresh survive?"""
    rows = []
    for sigma in (0.0, 0.1, 0.3, 0.6):
        s = seed_data(seed)
        ok, ov, ret, non = s["orig_k"], s["orig_v"], s["ret"], s["non"]
        g = torch.Generator().manual_seed(20_000 + seed)
        M = write_batch(torch.zeros(D, D), ok, ov)
        M = write_batch(M, s["d1_k"], s["d1_v"])
        for i in ret.tolist():
            value = ov[i] + sigma * torch.randn(D, generator=g)
            M = delta_write(M, ok[i], value)
        M = write_batch(M, s["d2_k"], s["d2_v"])
        e_ret, _ = measure(M, ok[ret], ov[ret])
        e_non, _ = measure(M, ok[non], ov[non])
        rows.append({
            "restabilization_noise_sigma": sigma,
            "reconsolidated_rel_err": round(e_ret.mean().item(), 4),
            "delta_rel_err": round((e_non.mean() - e_ret.mean()).item(), 4),
        })
    return rows


# ----------------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------------

def agg(values):
    """Mean, sample std, standard error and sign count for a list of floats."""
    n = len(values)
    mean = sum(values) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    sem = std / math.sqrt(n) if n else 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "sem": round(sem, 4),
        "t_stat": round(mean / sem, 3) if sem > 0 else None,
        "n_positive": sum(1 for v in values if v > 0),
        "n": n,
    }


def main():
    runs = [run_primary(seed) for seed in SEEDS]

    recon_err = [r["final_after_second_interference"]["reconsolidated"]["rel_err_mean"] for r in runs]
    non_err = [r["final_after_second_interference"]["not_reconsolidated"]["rel_err_mean"] for r in runs]
    deltas = [r["delta_rel_err"] for r in runs]
    delta_vs_ctrl = [r["delta_rel_err_vs_control"] for r in runs]
    collateral = [r["collateral_rel_err"] for r in runs]

    recon_acc = [r["final_after_second_interference"]["reconsolidated"]["acc@0.5"] for r in runs]
    non_acc = [r["final_after_second_interference"]["not_reconsolidated"]["acc@0.5"] for r in runs]

    # pooled per-pair accuracy over all seeds (32 pairs x 5 seeds = 160 per arm)
    pooled_recon = sum(recon_acc) / len(recon_acc)
    pooled_non = sum(non_acc) / len(non_acc)

    # delta_rel_err is err(not_reconsolidated) - err(reconsolidated), so a
    # POSITIVE mean delta means the reconsolidated half is more accurate.
    mean_delta = sum(deltas) / len(deltas)
    if mean_delta > 0.02:
        verdict = "helps"
    elif mean_delta < -0.02:
        verdict = "hurts"
    else:
        verdict = "neutral"

    load_rows = [load_sweep(s) for s in SEEDS]
    decay_rows = [decay_sweep(s) for s in SEEDS]
    noise_rows = [noisy_restabilization(s) for s in SEEDS]

    def sweep_summary(rows_by_seed, fields, label):
        """Average each numeric field over seeds, keeping the sweep coordinate."""
        out = []
        for i in range(len(rows_by_seed[0])):
            entry = {label: rows_by_seed[0][i][label]}
            for key in fields:
                vals = [rows[i][key] for rows in rows_by_seed]
                entry[key] = round(sum(vals) / len(vals), 4)
            out.append(entry)
        return out

    result = {
        "hypothesis": "read-triggered write (reconsolidation with the original value) "
                      "refreshes a delta-rule trace against later interference",
        "config": {
            "d": D,
            "n_original_pairs": N_PAIRS,
            "n_distractors_per_batch": N_DISTRACT,
            "n_reconsolidated": N_PAIRS // 2,
            "seeds": list(SEEDS),
            "recall_metric": "rel_err = ||M@k - v|| / ||v||; acc@thr = P(rel_err < thr)",
            "delta_convention": "delta_rel_err = err(not_reconsolidated) - err(reconsolidated); "
                                "positive delta means reconsolidation helped",
        },
        "PRIMARY": {
            "reconsolidated": {
                "rel_err_mean": round(sum(recon_err) / len(recon_err), 4),
                "rel_err_per_seed": recon_err,
                "acc@0.5_mean": pooled_recon,
                "acc@0.5_per_seed": recon_acc,
            },
            "not_reconsolidated": {
                "rel_err_mean": round(sum(non_err) / len(non_err), 4),
                "rel_err_per_seed": non_err,
                "acc@0.5_mean": pooled_non,
                "acc@0.5_per_seed": non_acc,
            },
            "delta": {
                "rel_err": agg(deltas),
                "acc@0.5": round(pooled_non - pooled_recon, 4),
                "verdict": verdict,
                "degenerate_accuracy_flag": (pooled_recon == 0.0 and pooled_non == 0.0),
                "note": ("hard accuracy is 0/0 at this load: 192 writes into d=128 exceed "
                         "capacity, so rel_err is the informative metric here; see "
                         "capacity_sweep for a non-degenerate accuracy comparison")
                        if (pooled_recon == 0.0 and pooled_non == 0.0) else None,
            },
        },
        "CONTROLS": {
            "noop_rewrite_with_retrieved_value": {
                "bitwise_unchanged_all_seeds": all(r["noop_rewrite_bitwise_identical"] for r in runs),
                "delta_rel_err": 0.0,
                "note": "rewriting with `retrieved` is an exact no-op (pred == retrieved), "
                        "which is why the tested operation uses the original value",
            },
            "no_reconsolidation": {
                "note": "same data and distractors, reconsolidation skipped; isolates the "
                        "refresh benefit from the collateral cost of 32 extra rank-1 writes",
                "refresh_benefit_vs_control": agg(delta_vs_ctrl),
                "collateral_damage_to_bystanders": agg(collateral),
            },
        },
        "SENSITIVITY": {
            "capacity_sweep": sweep_summary(
                load_rows,
                ["reconsolidated_rel_err", "not_reconsolidated_rel_err", "delta_rel_err",
                 "reconsolidated_acc@0.5", "not_reconsolidated_acc@0.5", "control_acc@0.5"],
                "n_pairs",
            ),
            "interference_decay": sweep_summary(
                decay_rows,
                ["reconsolidated_rel_err", "not_reconsolidated_rel_err", "delta_rel_err"],
                "distractor_batches_after_reconsolidation",
            ),
            "noisy_restabilization": sweep_summary(
                noise_rows,
                ["reconsolidated_rel_err", "delta_rel_err"],
                "restabilization_noise_sigma",
            ),
        },
        "per_seed": runs,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
