"""Step 4B: Adversarial confounder-misspecification study under true conditional null Y _|_ X | W."""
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
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "runs" / "misspec_adversarial"
SEED_ROOT = 202612107

# (kind, sigma_x, beta)
CONFIGS = (
    ("linear", 0.5, 0.5),
    ("linear", 0.5, 1.0),
    ("linear", 0.5, 2.0),
    ("linear", 1.0, 0.5),
    ("linear", 1.0, 1.0),
    ("linear", 1.0, 2.0),
    ("nonlinear", 0.5, 1.5),
)
SAMPLERS = ("oracle", "est_well", "misspec")


def gaussian_tv_exact(mu1: np.ndarray, s1: float, mu2: np.ndarray, s2: float) -> np.ndarray:
    """Exact total variation distance between N(mu1, s1^2) and N(mu2, s2^2)."""
    if abs(s1 - s2) < 1e-12:
        return 2.0 * norm.cdf(np.abs(mu1 - mu2) / (2.0 * s1)) - 1.0
    v1, v2 = s1 * s1, s2 * s2
    a = v2 - v1
    b = 2.0 * (mu2 * v1 - mu1 * v2)
    c = (mu1 * mu1) * v2 - (mu2 * mu2) * v1 - 2.0 * v1 * v2 * np.log(s2 / s1)
    disc = np.maximum(0.0, b * b - 4.0 * a * c)
    x1 = (-b - np.sqrt(disc)) / (2.0 * a)
    x2 = (-b + np.sqrt(disc)) / (2.0 * a)
    lo = np.minimum(x1, x2)
    hi = np.maximum(x1, x2)
    p_in = (norm.cdf((hi - mu1) / s1) - norm.cdf((lo - mu1) / s1)) - (
        norm.cdf((hi - mu2) / s2) - norm.cdf((lo - mu2) / s2)
    )
    return np.abs(p_in)


def gaussian_kl(mu1: np.ndarray, s1: float, mu2: np.ndarray, s2: float) -> np.ndarray:
    return np.log(s2 / s1) + (s1 * s1 + (mu1 - mu2) ** 2) / (2.0 * s2 * s2) - 0.5


def build_design(kind: str, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    if kind == "nonlinear":
        return np.column_stack((np.ones(len(w)), w, x, w * w, w * x, x * x))
    return np.column_stack((np.ones(len(w)), w, x))


def irls_l2_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, reg_lambda: float = 1.0) -> np.ndarray:
    """Fast exact Newton-Raphson L2 logistic regression matching sklearn LogisticRegression(C=1/reg_lambda)."""
    if y_tr.min() == y_tr.max():
        return np.full(len(X_te), float(y_tr[0]))
    p_dim = X_tr.shape[1]
    theta = np.zeros(p_dim, dtype=np.float64)
    pen = np.full(p_dim, reg_lambda, dtype=np.float64)
    pen[0] = 0.0  # unpenalized intercept
    for _ in range(18):
        eta = np.clip(X_tr @ theta, -30.0, 30.0)
        p = expit(eta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = X_tr.T @ (p - y_tr) + pen * theta
        H = (X_tr * w[:, None]).T @ X_tr
        H[np.diag_indices(p_dim)] += pen
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return expit(np.clip(X_te @ theta, -30.0, 30.0))


def check_irls() -> None:
    rng = np.random.default_rng(7)
    max_diff = 0.0
    for kind in ("linear", "nonlinear"):
        w = rng.standard_normal(512)
        x = rng.standard_normal(512)
        y = rng.integers(0, 2, 512)
        X_tr = build_design(kind, w[:256], x[:256])
        X_te = build_design(kind, w[256:], x[256:])
        p_fast = irls_l2_fit_predict(X_tr, y[:256], X_te, reg_lambda=1.0)
        if kind == "linear":
            m = LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(np.column_stack((w[:256], x[:256])), y[:256])
            p_ref = m.predict_proba(np.column_stack((w[256:], x[256:])))[:, 1]
        else:
            poly = PolynomialFeatures(degree=2, include_bias=False)
            m = LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(
                poly.fit_transform(np.column_stack((w[:256], x[:256]))), y[:256]
            )
            p_ref = m.predict_proba(poly.transform(np.column_stack((w[256:], x[256:]))))[:, 1]
        max_diff = max(max_diff, float(np.max(np.abs(p_fast - p_ref))))
    print(f"IRLS max diff vs sklearn = {max_diff:.3e}")
    assert max_diff < 1e-7


def fit_sampler(kind: str, sampler: str, sigma_x: float, w_unlab: np.ndarray, x_unlab: np.ndarray, w_eval: np.ndarray):
    if sampler == "oracle":
        mu = ((w_eval ** 2 - 1.0) / np.sqrt(2.0)) if kind == "nonlinear" else w_eval
        return mu, sigma_x

    if kind == "linear":
        if sampler == "est_well":
            A = np.column_stack((np.ones(len(w_unlab)), w_unlab))
            coef, *_ = np.linalg.lstsq(A, x_unlab, rcond=None)
            sd = float(np.std(x_unlab - A @ coef, ddof=2))
            return coef[0] + coef[1] * w_eval, sd
        return np.full(len(w_eval), float(np.mean(x_unlab))), float(np.std(x_unlab, ddof=1))

    if sampler == "est_well":
        A = np.column_stack((np.ones(len(w_unlab)), w_unlab, w_unlab ** 2))
        coef, *_ = np.linalg.lstsq(A, x_unlab, rcond=None)
        sd = float(np.std(x_unlab - A @ coef, ddof=3))
        return coef[0] + coef[1] * w_eval + coef[2] * (w_eval ** 2), sd
    A = np.column_stack((np.ones(len(w_unlab)), w_unlab))
    coef, *_ = np.linalg.lstsq(A, x_unlab, rcond=None)
    sd = float(np.std(x_unlab - A @ coef, ddof=2))
    return coef[0] + coef[1] * w_eval, sd


def evaluate(task: tuple[int, int, int, int, int, int]) -> list[dict]:
    cfg_idx, dataset, seed_root, n_eval, n_unlab, k = task
    kind, sigma_x, beta_val = CONFIGS[cfg_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, cfg_idx, dataset]))

    w_u = rng.standard_normal(n_unlab)
    mu_u = ((w_u ** 2 - 1.0) / np.sqrt(2.0)) if kind == "nonlinear" else w_u
    x_u = mu_u + sigma_x * rng.standard_normal(n_unlab)

    w_e = rng.standard_normal(n_eval)
    mu_e_true = ((w_e ** 2 - 1.0) / np.sqrt(2.0)) if kind == "nonlinear" else w_e
    x_e = mu_e_true + sigma_x * rng.standard_normal(n_eval)
    y_e = rng.binomial(1, expit(beta_val * mu_e_true))

    tr = slice(0, n_eval // 2)
    te = slice(n_eval // 2, n_eval)
    w_tr, w_te = w_e[tr], w_e[te]
    y_tr, y_te = y_e[tr], y_e[te]

    X_orig_tr = build_design(kind, w_tr, x_e[tr])
    X_orig_te = build_design(kind, w_te, x_e[te])
    # Fit theta_orig explicitly so HRT can score on X_cand_te fast
    p_dim = X_orig_tr.shape[1]
    theta_orig = np.zeros(p_dim, dtype=np.float64)
    pen = np.ones(p_dim, dtype=np.float64)
    pen[0] = 0.0
    if y_tr.min() == y_tr.max():
        p_orig_te = np.full(len(y_te), float(y_tr[0]))
        const_y = float(y_tr[0])
        is_const = True
    else:
        is_const = False
        for _ in range(18):
            p = expit(np.clip(X_orig_tr @ theta_orig, -30.0, 30.0))
            w_ir = np.maximum(p * (1.0 - p), 1e-12)
            grad = X_orig_tr.T @ (p - y_tr) + pen * theta_orig
            H = (X_orig_tr * w_ir[:, None]).T @ X_orig_tr
            H[np.diag_indices(p_dim)] += pen
            step = np.linalg.solve(H, grad)
            theta_orig -= step
            if np.max(np.abs(step)) < 1e-9:
                break
        p_orig_te = expit(np.clip(X_orig_te @ theta_orig, -30.0, 30.0))
    r0 = float(np.mean((y_te - p_orig_te) ** 2))

    rows = []
    for sampler in SAMPLERS:
        mu_hat, sd_hat = fit_sampler(kind, sampler, sigma_x, w_u, x_u, w_e)
        kl = float(np.mean(gaussian_kl(mu_e_true, sigma_x, mu_hat, sd_hat)))
        tv = float(np.mean(gaussian_tv_exact(mu_e_true, sigma_x, mu_hat, sd_hat)))
        draws = mu_hat[:, None] + sd_hat * rng.standard_normal((n_eval, k))

        w_crt = 0
        w_hrt = 0
        for d_idx in range(k):
            xd_tr = draws[tr, d_idx]
            xd_te = draws[te, d_idx]
            X_c_tr = build_design(kind, w_tr, xd_tr)
            X_c_te = build_design(kind, w_te, xd_te)
            p_c_te = irls_l2_fit_predict(X_c_tr, y_tr, X_c_te, reg_lambda=1.0)
            p_h_te = np.full(len(y_te), const_y) if is_const else expit(np.clip(X_c_te @ theta_orig, -30.0, 30.0))
            r_c = float(np.mean((y_te - p_c_te) ** 2))
            r_h = float(np.mean((y_te - p_h_te) ** 2))
            w_crt += r_c <= r0 + 1e-14
            w_hrt += r_h <= r0 + 1e-14

        p_crt = (1 + w_crt) / (k + 1)
        p_hrt = (1 + w_hrt) / (k + 1)
        rows.append(
            dict(
                config=cfg_idx,
                kind=kind,
                sigma_x=sigma_x,
                beta=beta_val,
                sampler=sampler,
                dataset=dataset,
                p_crt=p_crt,
                p_hrt=p_hrt,
                rej_crt=int(p_crt <= 0.05),
                rej_hrt=int(p_hrt <= 0.05),
                mean_kl=kl,
                mean_tv=tv,
            )
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--replacements", type=int, default=79)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    check_irls()
    if args.check:
        return

    out_dir = args.output / "full"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tasks = [(c, d, SEED_ROOT, 512, 2000, args.replacements) for c in range(len(CONFIGS)) for d in range(args.replicates)]
    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(evaluate, tasks):
            recs.extend(rows)

    df = pd.DataFrame(recs)
    df.to_csv(out_dir / "decisions.csv.gz", index=False, compression="gzip")

    sum_df = (
        df.groupby(["config", "kind", "sigma_x", "beta", "sampler"], as_index=False)
        .agg(
            datasets=("dataset", "nunique"),
            mean_tv=("mean_tv", "mean"),
            mean_kl=("mean_kl", "mean"),
            type1_crt=("rej_crt", "mean"),
            type1_hrt=("rej_hrt", "mean"),
        )
        .sort_values(["config", "sampler"])
    )
    sum_df.to_csv(out_dir / "summary.csv", index=False)
    print(sum_df.to_string(index=False))

    manifest = {
        "seed_root": SEED_ROOT,
        "replicates": args.replicates,
        "K": args.replacements,
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
