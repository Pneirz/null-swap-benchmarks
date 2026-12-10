"""Monte Carlo check of the power theory in POWER_THEORY.md.

Study A  (package protocol): repeated K-fold CV on one dataset, K persistent
         pseudo-columns (global permutations of the target, seeded exactly as
         ``null_swap.core.nullswap_delta``). Decisions per dataset:
           - NS rank test     : p_perm <= alpha            (package p_perm)
           - LOCO-perm        : rank of CV_S - CV_c        (must equal NS)
           - LOCO naive       : CV_S > CV_{S+j}
           - oracle F-test    : partial F on the full data
Study B  (independent datasets): fresh test rows, Student t on
         M dataset-level contrasts, for Delta_K (null-swap) and G (LOCO).

OLS without intercept, X ~ N(0, I), sigma = 1. Fits use Frisch-Waugh updates
of the context-only fit, which equal full refits up to rounding; ``--check``
verifies this against the package itself.

Run from the repo root:
    python -B -m extra_experiments.power_theory.sim_power --out extra_experiments/power_theory/results
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import stats
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Study A: package protocol
# ---------------------------------------------------------------------------

def protocol_scores(X, y, s_idx, j, K, R, F, seed):
    """Pooled CV scores, replicating nullswap_delta's splits and permutations.

    Returns dict with per-fold arrays:
      mse_S (RF,), mse_real (RF,), mse_pseudo (RF, K)  [pseudo in train+test],
      mse_null (RF, K) [trained on pseudo, tested on real target].
    """
    n = X.shape[0]
    perm_rng = np.random.default_rng([seed, j])
    pseudo = np.stack([X[perm_rng.permutation(n), j] for _ in range(K)], axis=1)
    XS = X[:, s_idx]
    xj = X[:, j]
    C = np.column_stack([xj, pseudo])  # n x (K+1): real first
    out_S, out_C, out_null = [], [], []
    for rep in range(R):
        kf = KFold(n_splits=F, shuffle=True, random_state=seed + rep)
        for tr, te in kf.split(X):
            XStr, XSte = XS[tr], XS[te]
            A = np.linalg.solve(XStr.T @ XStr, XStr.T)
            aS = A @ y[tr]
            rS_tr = y[tr] - XStr @ aS
            rS_te = y[te] - XSte @ aS
            Gam = A @ C[tr]
            Ctr_p = C[tr] - XStr @ Gam
            gam = (Ctr_p.T @ rS_tr) / np.einsum("ij,ij->j", Ctr_p, Ctr_p)
            Cte_p = C[te] - XSte @ Gam
            res = rS_te[:, None] - Cte_p * gam
            out_C.append((res**2).mean(0))
            xte_p = xj[te][:, None] - XSte @ Gam[:, 1:]
            res_null = rS_te[:, None] - xte_p * gam[1:]
            out_null.append((res_null**2).mean(0))
            out_S.append(float((rS_te**2).mean()))
    out_C = np.array(out_C)
    return {
        "mse_S": np.array(out_S),
        "mse_real": out_C[:, 0],
        "mse_pseudo": out_C[:, 1:],
        "mse_null": np.array(out_null),
    }


def ftest_p(X, y, s_idx, j):
    n, d = X.shape[0], len(s_idx) + 1
    XS = X[:, s_idx]
    XF = X[:, list(s_idx) + [j]]
    rss_s = np.sum((y - XS @ np.linalg.lstsq(XS, y, rcond=None)[0]) ** 2)
    rss_f = np.sum((y - XF @ np.linalg.lstsq(XF, y, rcond=None)[0]) ** 2)
    fstat = (rss_s - rss_f) / (rss_f / (n - d))
    return float(stats.f.sf(fstat, 1, n - d)), float(fstat)


def study_a_cell(args):
    n, s, eta_eff, K, R, F, M, alpha, base_seed = args
    J = eta_eff / (n - s)
    b = np.sqrt(J)
    d = s + 1
    j = s  # target is the last column
    s_idx = list(range(s))
    m_rank = int(round(alpha * (K + 1)))  # reject iff #wins <= m_rank - 1
    rows = []
    for rep in range(M):
        seed = base_seed + rep
        rng = np.random.default_rng([base_seed, 7, rep])
        X = rng.standard_normal((n, d))
        beta = np.ones(d)
        beta[j] = b
        y = X @ beta + rng.standard_normal(n)
        sc = protocol_scores(X, y, s_idx, j, K, R, F, seed)
        pool_S = sc["mse_S"].mean()
        pool_real = sc["mse_real"].mean()
        pool_pseudo = sc["mse_pseudo"].mean(0)
        wins_ns = int(np.sum(pool_pseudo <= pool_real))
        # LOCO calibrated by the same pseudo-columns: G_c = CV_S - CV_c
        g_real = pool_S - pool_real
        g_pseudo = pool_S - pool_pseudo
        wins_lp = int(np.sum(g_pseudo >= g_real))
        p_f, fstat = ftest_p(X, y, s_idx, j)
        delta = float(np.mean(sc["mse_null"].mean(1) - sc["mse_real"]))
        rows.append({
            "n": n, "s": s, "eta_eff": eta_eff, "K": K, "R": R, "F": F,
            "rep": rep,
            "reject_ns": wins_ns <= m_rank - 1,
            "reject_loco_perm": wins_lp <= m_rank - 1,
            "same_decision": (wins_ns == wins_lp),
            "reject_loco_naive": pool_S > pool_real,
            "reject_ftest": p_f <= alpha,
            "delta_cv": delta,
            "gain_cv": float(g_real),
            "fstat": fstat,
        })
    return rows


# ---------------------------------------------------------------------------
# Study B: independent datasets, fresh test rows
# ---------------------------------------------------------------------------

def study_b_dataset(rng, n_tr, s, b, K, n_te):
    d = s + 1
    j = s
    X = rng.standard_normal((n_tr, d))
    beta = np.ones(d)
    beta[j] = b
    y = X @ beta + rng.standard_normal(n_tr)
    XS = X[:, :s]
    xj = X[:, j]
    A = np.linalg.solve(XS.T @ XS, XS.T)
    aS = A @ y
    rS = y - XS @ aS
    pseudo = np.stack([xj[rng.permutation(n_tr)] for _ in range(K)], axis=1)
    Cm = np.column_stack([xj, pseudo])
    Gam = A @ Cm
    Cp = Cm - XS @ Gam
    gam = (Cp.T @ rS) / np.einsum("ij,ij->j", Cp, Cp)
    # coefficient vectors on (X_S, x_j): S-part aS - Gam*gam, j-part gam
    coefS = aS[:, None] - Gam * gam  # s x (K+1)
    if n_te is None:  # population risk: 1 + ||a - beta||^2
        dev_S = coefS - beta[:s, None]
        risk_c = 1 + np.sum(dev_S**2, axis=0) + (gam - b) ** 2
        risk_abl = 1 + np.sum((aS - beta[:s]) ** 2) + b**2
    else:
        Xt = rng.standard_normal((n_te, d))
        yt = Xt @ beta + rng.standard_normal(n_te)
        pred = Xt[:, :s] @ coefS + Xt[:, [j]] * gam  # real x_j at test
        risk_c = np.mean((yt[:, None] - pred) ** 2, axis=0)
        risk_abl = np.mean((yt - Xt[:, :s] @ aS) ** 2)
    r_orig = risk_c[0]
    delta = float(np.mean(risk_c[1:]) - r_orig)
    gain = float(risk_abl - r_orig)
    return delta, gain


def study_b_cell(args):
    n_tr, s, eta, K, n_te, M, n_studies, alpha, base_seed = args
    J = eta / n_tr
    b = np.sqrt(J)
    rng = np.random.default_rng([base_seed, 11, n_tr, s, int(eta * 100), K,
                                 0 if n_te is None else n_te])
    D = np.empty((n_studies, M))
    G = np.empty((n_studies, M))
    for i in range(n_studies):
        for k in range(M):
            D[i, k], G[i, k] = study_b_dataset(rng, n_tr, s, b, K, n_te)
    crit = stats.t.ppf(1 - alpha, M - 1)

    def rej(Z):
        t = Z.mean(1) / (Z.std(1, ddof=1) / np.sqrt(M))
        return float(np.mean(t > crit))

    flatD, flatG = D.ravel() * n_tr, G.ravel() * n_tr
    return {
        "n_tr": n_tr, "s": s, "eta": eta, "K": K,
        "n_te": "inf" if n_te is None else n_te, "M": M,
        "n_studies": n_studies,
        "power_ns": rej(D), "power_loco": rej(G),
        "mean_nD": float(flatD.mean()), "var_nD": float(flatD.var(ddof=1)),
        "mean_nG": float(flatG.mean()), "var_nG": float(flatG.var(ddof=1)),
    }


# ---------------------------------------------------------------------------
# Cross-check against the package
# ---------------------------------------------------------------------------

def check_against_package(n_datasets=3):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error
    from null_swap.core import nullswap_delta

    worst = 0.0
    for rep in range(n_datasets):
        rng = np.random.default_rng([99, rep])
        n, s, K, R, F = 60, 4, 7, 3, 5
        X = rng.standard_normal((n, s + 1))
        y = X @ np.r_[np.ones(s), 0.3] + rng.standard_normal(n)
        seed = 27 + rep
        ev = nullswap_delta(
            X, y, context_indices=list(range(s)), target_idx=s,
            estimator_factory=lambda _s: LinearRegression(fit_intercept=False),
            task_type="regression", metric_fn=mean_squared_error,
            n_repeats=R, n_folds=F, n_permutations=K, random_seed=seed,
            return_all=True, higher_is_better=False,
        )
        sc = protocol_scores(X, y, list(range(s)), s, K, R, F, seed)
        mine_delta = sc["mse_null"].mean(1) - sc["mse_real"]
        worst = max(
            worst,
            np.max(np.abs(np.array(ev.orig_scores) - sc["mse_real"])),
            np.max(np.abs(np.array(ev.pseudo_scores).T - sc["mse_pseudo"])),
            np.max(np.abs(np.array(ev.fold_deltas) - mine_delta)),
        )
    return worst


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--M", type=int, default=2000, help="datasets per cell, study A")
    ap.add_argument("--studies", type=int, default=2000, help="studies per cell, study B")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    if args.check:
        err = check_against_package()
        print(f"max |fast - package| = {err:.3e}")
        if err > 1e-9:
            raise SystemExit("fast implementation does not match the package")

    alpha = 0.05
    cells_a = [(100, s, eta, 19, 20, 5, args.M, alpha, 1000)
               for s in (1, 10, 40) for eta in (0, 1, 2, 4, 8)]
    # protocol variations at s=1, eta=4: repeats and number of pseudo-columns
    cells_a += [(100, 1, 4, 19, R, 5, args.M, alpha, 1000) for R in (1, 5)]
    cells_a += [(100, 1, eta, 99, 20, 5, args.M // 2, alpha, 1000) for eta in (0, 4)]

    cells_b = [(100, s, eta, K, n_te, 10, args.studies, alpha, 2000)
               for s in (1, 10) for K in (1, 19) for n_te in (None, 100)
               for eta in (0, 1, 2, 4, 8)]
    # proportional setting: n=64, d=48, J=0.04 (eta = 2.56), K=20
    cells_b += [(64, 47, eta, 20, None, M, args.studies // 2, alpha, 3000)
                for eta in (0, 0.04 * 64) for M in (5, 10, 30)]

    with Pool(args.workers) as pool:
        res_a = pool.map(study_a_cell, cells_a, chunksize=1)
        res_b = pool.map(study_b_cell, cells_b, chunksize=1)

    import csv
    rows_a = [r for cell in res_a for r in cell]
    with open(os.path.join(args.out, "study_a_datasets.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_a[0]))
        w.writeheader()
        w.writerows(rows_a)
    with open(os.path.join(args.out, "study_b_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res_b[0]))
        w.writeheader()
        w.writerows(res_b)
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump({
            "M_study_a": args.M, "studies_b": args.studies,
            "numpy": np.__version__, "seconds": time.time() - t0,
        }, fh, indent=2)
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
