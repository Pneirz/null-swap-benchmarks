"""When does adding a target-unrelated column help or hurt? (least squares)

Minimum-norm least squares (OLS when p < n), isotropic Gaussian design,
signal on the first 5 coordinates with ||beta||^2 = r2, noise sigma^2 = 1.
Population risk of a fit a is 1 + ||a - beta||^2 (exact for this design).

Exact expected risk with p columns (Gaussian design):
    p < n - 1 : 1 * (n - 1) / (n - p - 1)                        [all signal in]
    p > n + 1 : 1 + r2 * (1 - n/p) + n / (p - n - 1)             [min-norm]
The capacity tax of one null column is tau(p) = E R(p+1) - E R(p);
LOCO on a null column has E G = -tau(p).

Paired Monte Carlo: same data, fit with p columns and with p+1 (one extra
independent column), record the risk change and how often it is negative.

    python -B -m extra_experiments.power_theory.sim_dimensionality
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


def exact_risk(p: int, n: int, r2: float) -> float:
    if p < n - 1:
        return (n - 1) / (n - p - 1)
    if p > n + 1:
        return 1 + r2 * (1 - n / p) + n / (p - n - 1)
    return float("nan")


def fit_minnorm(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def paired(n, p, r2, reps, rng, s_signal=5):
    beta = np.zeros(p + 1)
    beta[:s_signal] = np.sqrt(r2 / s_signal)
    d = np.empty(reps)
    for i in range(reps):
        X = rng.standard_normal((n, p + 1))
        y = X @ beta + rng.standard_normal(n)
        a_p = fit_minnorm(X[:, :p], y)
        a_q = fit_minnorm(X, y)
        r_p = 1 + np.sum((a_p - beta[:p]) ** 2) + beta[p] ** 2
        r_q = 1 + np.sum((a_q - beta) ** 2)
        d[i] = r_q - r_p
    return d


def main():
    import argparse
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="optional CSV path")
    ap.add_argument("--replicates", type=int, default=4000)
    args = ap.parse_args()
    n, reps = 50, args.replicates
    rng = np.random.default_rng(20261119)
    rows = []
    print(f"n={n}, sigma^2=1, signal on 5 coords; tau = E[R(p+1)-R(p)]")
    print(f"{'SNR':>4} {'p':>4} | {'tau exact':>10} {'tau MC':>10} {'MC se':>8} | P(noise helps)")
    for r2 in (0.5, 4.0):
        for p in (5, 20, 40, 45, 60, 80, 100, 150, 200, 400):
            d = paired(n, p, r2, reps, rng)
            ex = exact_risk(p + 1, n, r2) - exact_risk(p, n, r2)
            se = d.std(ddof=1) / np.sqrt(reps)
            print(f"{r2:4.1f} {p:4d} | {ex:10.4f} {d.mean():10.4f} "
                  f"{se:8.4f} | {np.mean(d < 0):.3f}")
            rows.append({"n": n, "snr": r2, "p": p, "reps": reps,
                         "tau_exact": ex, "tau_mc": float(d.mean()),
                         "tau_mc_se": float(se),
                         "p_noise_helps": float(np.mean(d < 0))})
        if r2 > 1:
            p_star = n / (1 - 1 / np.sqrt(r2))
            print(f"     predicted sign change (SNR>1): p* = n/(1-SNR^-1/2) = {p_star:.0f}")
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
