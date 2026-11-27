"""How discriminative is a Plucker-space retrieval key?

|det(U^T V)| for k-orthonormal U,V is the Plucker inner product of the two
k-subspaces (Cauchy-Binet), equal to prod_i cos(theta_i) over principal angles.
Question: at r=32/64/128 and k=2/4, can a query rank a truly-related subspace
above thousands of random ones?

Run: python3 experiments/plucker_keys.py
"""
import numpy as np

rng = np.random.default_rng(0)


def subs(r, k, n):
    a = rng.standard_normal((n, r, k))
    q, _ = np.linalg.qr(a)
    return q[..., :k]


def dets(u, v):
    return np.abs(np.linalg.det(np.einsum("nri,nrj->nij", u, v)))


def noise_floor(r, k, n=20000):
    d = dets(subs(r, k, n), subs(r, k, n))
    return d.mean(), np.quantile(d, 0.99), d.max()


def ranking(r, k, slots=4096):
    u = subs(r, k, 1)
    base = dets(u, subs(r, k, slots))
    # true neighbour shares one direction with the query
    basis = np.eye(r)[:, :k].astype(float)
    basis[:, 0] = u[0, :, 0]
    basis = np.linalg.qr(basis)[0]
    true = dets(u, basis[None])[0]
    return true, np.median(base), np.quantile(base, 0.99), (base < true).sum(), slots


if __name__ == "__main__":
    print("noise floor |det| between random subspace pairs")
    for r in (16, 32, 64, 128):
        for k in (2, 4):
            if k <= r:
                mean, p99, mx = noise_floor(r, k, 4000)
                print(f"  r={r:3d} k={k}: mean={mean:.4f} p99={p99:.4f} max={mx:.4f}")
    print("\nranking a truly-related subspace among random slots")
    for k in (2, 4):
        for r in (32, 64):
            true, med, p99, beat, n = ranking(r, k)
            print(
                f"  r={r} k={k}: true={true:.3f} noise_p50={med:.3f} p99={p99:.3f} "
                f"beats {beat}/{n} ({100 * beat / n:.1f}%)"
            )


def shortlist_recall(r, k, slots=4096, k_short=64, trials=200):
    """Stage-1 recall: is the true slot inside the top-K shortlist?"""
    hits = 0
    for _ in range(trials):
        u = subs(r, k, 1)
        base = dets(u, subs(r, k, slots))
        basis = np.eye(r)[:, :k].astype(float)
        basis[:, 0] = u[0, :, 0]
        basis = np.linalg.qr(basis)[0]
        true = dets(u, basis[None])[0]
        best = np.sort(base)[::-1][:k_short]
        hits += true > best[-1]
    return hits / trials


def multilag_gain(r, k, slots=4096, lags=4, trials=300):
    """Does averaging |det| over several lags improve ranking? both sides get lags."""
    single, multi = [], []
    for _ in range(trials):
        q = subs(r, k, lags)                      # lags x r x k
        noise = subs(r, k, slots * lags).reshape(slots, lags, r, k)
        basis = np.eye(r)[:, :k].astype(float)
        basis[:, 0] = q[0, :, 0]
        basis = np.linalg.qr(basis)[0]
        true_slot = np.repeat(basis[None], lags, axis=0)
        s_true_multi = dets(q, true_slot).mean()
        s_noise_multi = np.abs(
            np.linalg.det(np.einsum("lri,nlrj->nlij", q, noise))
        ).mean(axis=1)
        multi.append((s_noise_multi < s_true_multi).mean())
        s_true_one = dets(q[:1], np.repeat(true_slot[None, 0], lags, 0)).mean()
        s_noise_one = np.abs(
            np.linalg.det(np.einsum("lri,nlrj->nlij", q[:1], noise))
        ).mean(axis=1)
        single.append((s_noise_one < s_true_one).mean())
    return float(np.mean(single)), float(np.mean(multi))
