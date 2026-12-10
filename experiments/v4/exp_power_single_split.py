"""Single-split asymptotic power theorem: exact numerical tables and finite-sample OLS verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "runs" / "power_single_split"
SEED_ROOT = 202612101


def f_t_null(t: np.ndarray | float, r: float) -> np.ndarray:
    """Exact null CDF P(2*sqrt(r)*W1*W2 - r*W1^2 <= t) for iid standard normal W1, W2."""
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    # Gauss-Hermite quadrature on Z = |W1| via half-normal integral on (0, inf)
    # Use 120-point Gauss-Legendre on u = Phi(|z|) in (0.5, 1) -> z = Phi^{-1}(u)
    nodes, weights = np.polynomial.legendre.leggauss(120)
    u = 0.5 + 0.25 * (nodes + 1.0)  # maps [-1, 1] -> [0.5, 1.0]
    w_u = 0.25 * weights * 2.0  # density of |Z| is 2*phi(z) dz = 2 du on (0.5, 1)
    # Clip extreme endpoint slightly away from 1.0
    u = np.clip(u, 0.5 + 1e-12, 1.0 - 1e-12)
    z = stats.norm.ppf(u)  # shape (M,)
    arg = (t_arr[:, None] + r * (z[None, :] ** 2)) / (2.0 * np.sqrt(r) * z[None, :])
    vals = stats.norm.cdf(arg) @ w_u
    return vals[0] if np.ndim(t) == 0 else vals


def power_single_split_exact(eta: float, K: int, m: int, rho: float) -> float:
    """Exact limiting power Pow^{split}_{K,m,rho}(eta) via 2D Gauss-Hermite quadrature."""
    r = (1.0 - rho) / rho
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(65)  # standard normal expectation
    # W_tr ~ N(sqrt(rho*eta), 1), W_te ~ N(sqrt((1-rho)*eta), 1)
    w_tr = np.sqrt(rho * eta) + gh_x[:, None]
    w_te = np.sqrt((1.0 - rho) * eta) + gh_x[None, :]
    t0 = 2.0 * np.sqrt(r) * w_tr * w_te - r * (w_tr ** 2)
    p_win = 1.0 - f_t_null(t0.ravel(), r).reshape(t0.shape)
    probs = stats.binom.cdf(m - 1, K, np.clip(p_win, 0.0, 1.0))
    weights = np.outer(gh_w, gh_w) / (2.0 * np.pi)
    # hermegauss weights already integrate against exp(-x^2/2); normalize by sum(gh_w)^2
    weights = np.outer(gh_w, gh_w) / (np.sum(gh_w) ** 2)
    return float(np.sum(probs * weights))


def power_single_split_mc(eta: float, K: int, m: int, rho: float, n_mc: int = 2_000_000, seed: int = 42) -> float:
    """Monte Carlo verification using direct draws of (W_tr0, W_te0) and exact F_{T,null}."""
    r = (1.0 - rho) / rho
    rng = np.random.default_rng(seed)
    w_tr = np.sqrt(rho * eta) + rng.standard_normal(n_mc)
    w_te = np.sqrt((1.0 - rho) * eta) + rng.standard_normal(n_mc)
    t0 = 2.0 * np.sqrt(r) * w_tr * w_te - r * (w_tr ** 2)
    # Evaluate F_{T,null} on an interpolation grid for speed and accuracy
    grid = np.linspace(-30.0, 40.0, 2001)
    cdf_grid = f_t_null(grid, r)
    f_vals = np.interp(t0, grid, cdf_grid, left=0.0, right=1.0)
    p_win = np.clip(1.0 - f_vals, 0.0, 1.0)
    return float(np.mean(stats.binom.cdf(m - 1, K, p_win)))


def loco_null_limit(rho: float) -> float:
    r = (1.0 - rho) / rho
    return float(0.5 - np.arctan(np.sqrt(r) / 2.0) / np.pi)


def solve_budget() -> pd.DataFrame:
    rows = []
    for rho in (0.5, 0.7, 0.8):
        for K, m in ((19, 1), (39, 2), (79, 4), (99, 5), (999, 50)):
            eta80 = optimize.brentq(lambda e: power_single_split_exact(e, K, m, rho) - 0.80, 0.01, 60.0)
            eta90 = optimize.brentq(lambda e: power_single_split_exact(e, K, m, rho) - 0.90, 0.01, 80.0)
            mc80 = power_single_split_mc(eta80, K, m, rho, n_mc=500_000, seed=int(1000 * rho + K))
            rows.append(
                dict(
                    rho=rho,
                    r=(1.0 - rho) / rho,
                    K=K,
                    m=m,
                    alpha=m / (K + 1),
                    eta80=float(eta80),
                    eta90=float(eta90),
                    ratio80_vs_np=float(eta80 / 6.182557),
                    mc_check_at_eta80=float(mc80),
                    loco_null_limit=loco_null_limit(rho),
                )
            )
    return pd.DataFrame(rows)


def scan_split_fraction() -> pd.DataFrame:
    rows = []
    for rho in np.round(np.linspace(0.50, 0.90, 9), 2):
        eta80 = optimize.brentq(lambda e: power_single_split_exact(e, 19, 1, float(rho)) - 0.80, 0.01, 60.0)
        rows.append(dict(rho=float(rho), K=19, m=1, eta80=float(eta80), loco_null_limit=loco_null_limit(float(rho))))
    return pd.DataFrame(rows)


def sim_cell(task: tuple[int, int, float, int, float, str, int, int]) -> dict:
    N, s, rho, K, eta, mode, n_reps, seed_idx = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, seed_idx]))
    n_tr = int(np.floor(rho * N))
    n_te = N - n_tr
    d = s + 1
    b = np.sqrt(eta / N)
    beta = np.ones(d)
    beta[s] = b

    rej_rank = 0
    rej_loco = 0
    for _ in range(n_reps):
        X = rng.standard_normal((N, d))
        y = X @ beta + rng.standard_normal(N)
        Xtr, Xte = X[:n_tr], X[n_tr:]
        ytr, yte = y[:n_tr], y[n_tr:]
        XS_tr, XS_te = Xtr[:, :s], Xte[:, :s]
        xj = X[:, s]

        # Reduced fit on X_S
        aS, *_ = np.linalg.lstsq(XS_tr, ytr, rcond=None)
        rS_tr = ytr - XS_tr @ aS
        rS_te = yte - XS_te @ aS

        # Candidate columns (N, K+1): col 0 is real xj
        if mode == "gaussian_draw":
            repl = rng.standard_normal((N, K))
        elif mode == "row_perm":
            repl = np.column_stack([xj[rng.permutation(N)] for _ in range(K)])
        else:
            raise ValueError(mode)
        C = np.column_stack([xj, repl])
        Ctr, Cte = C[:n_tr], C[n_tr:]

        # Vectorized Frisch-Waugh OLS across all K+1 columns
        A = np.linalg.solve(XS_tr.T @ XS_tr, XS_tr.T)
        Gam = A @ Ctr  # (s, K+1)
        Ctr_p = Ctr - XS_tr @ Gam
        denom = np.einsum("ij,ij->j", Ctr_p, Ctr_p)
        gam = (Ctr_p.T @ rS_tr) / denom
        Cte_p = Cte - XS_te @ Gam
        res_te = rS_te[:, None] - Cte_p * gam[None, :]
        mse_te = np.mean(res_te ** 2, axis=0)
        mse_S = float(np.mean(rS_te ** 2))

        wins = int(np.sum(mse_te[1:] <= mse_te[0] + 1e-14))
        rej_rank += (wins == 0)
        rej_loco += (mse_S > mse_te[0])

    theo_rank = power_single_split_exact(eta, K, 1, rho)
    theo_loco = loco_null_limit(rho) if eta == 0 else np.nan
    return dict(
        N=N,
        s=s,
        rho=rho,
        n_tr=n_tr,
        n_te=n_te,
        K=K,
        eta=eta,
        mode=mode,
        replicates=n_reps,
        sim_rank_power=rej_rank / n_reps,
        theo_rank_power=theo_rank,
        diff_rank=rej_rank / n_reps - theo_rank,
        sim_loco_naive=rej_loco / n_reps,
        theo_loco_null=theo_loco,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--replicates", type=int, default=4000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    n_reps = 100 if args.smoke else args.replicates
    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    budget_df = solve_budget()
    budget_df.to_csv(args.output / "single_split_budget.csv", index=False)

    scan_df = scan_split_fraction()
    scan_df.to_csv(args.output / "split_fraction_scan.csv", index=False)

    tasks = []
    idx = 0
    for mode in ("gaussian_draw", "row_perm"):
        for N in (100, 400, 1600):
            for s in (1, 10):
                for rho in (0.5, 0.8):
                    for eta in (0.0, 4.0, 8.0, 12.0, 16.0):
                        tasks.append((N, s, rho, 19, eta, mode, n_reps, idx))
                        idx += 1

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sim_rows = list(pool.map(sim_cell, tasks))

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(args.output / "single_split_sim.csv", index=False)

    manifest = {
        "seed_root": SEED_ROOT,
        "replicates": n_reps,
        "smoke": args.smoke,
        "seconds": time.perf_counter() - t0,
        "max_abs_mc_vs_quad_diff": float(
            np.max(np.abs(budget_df["mc_check_at_eta80"] - 0.80))
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {manifest['seconds']:.2f}s; max MC diff at eta80 = {manifest['max_abs_mc_vs_quad_diff']:.4f}")
    print(budget_df.to_string(index=False))


if __name__ == "__main__":
    main()
