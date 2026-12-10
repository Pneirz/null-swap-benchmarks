"""Step 4: Continuous-target benchmark with nonlinear heteroscedastic Q_j on disjoint Credit Default rows."""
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
from scipy.stats import beta, norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fast_pairwise import PairwiseContextCache

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_default.csv.gz"
DEFAULT_OUT = ROOT / "runs" / "continuous_target"
SEED_EVAL = 202612103

_DF = pd.read_csv(DATA_PATH)
REAL = _DF.drop(columns=["target"]).to_numpy(dtype=np.float64)
W_MEAN = REAL.mean(axis=0)
W_SD = REAL.std(axis=0)
IDX_1, IDX_2 = 0, 11
UNLABELED_N = 5000
EVAL_N = 512

U1_ALL = (REAL[:, IDX_1] - W_MEAN[IDX_1]) / W_SD[IDX_1]
U2_ALL = (REAL[:, IDX_2] - W_MEAN[IDX_2]) / W_SD[IDX_2]
MU_ALL = 0.6 * np.sin(U1_ALL) + 0.5 * U2_ALL
SIG_ALL = 0.5 + 0.35 * expit(U1_ALL - U2_ALL)
ETA0_ALL = 0.4 * U1_ALL - 0.3 * U2_ALL

# Entries: 0=X_cont, 1=B, 2=Z_cont, 3=V_cont, followed by W23
ENTRIES = ((0, (1,)), (2, (0, 1)), (0, (1, 2)), (3, (0, 1, 2)))
METHODS = ("conditional_refit_rank", "hrt_rank", "loco_holdout_z")
CONFIGS = (
    ("block_null", "oracle"),
    ("interaction", "oracle"),
    ("block_null", "hgbr_hetero"),
    ("interaction", "hgbr_hetero"),
    ("block_null", "linear_homo"),
    ("interaction", "linear_homo"),
)


def compute_exact_truths() -> dict[str, tuple[float, float, float, float]]:
    """Exact Brier Bayes gains by Gauss-Hermite quadrature over all 30,000 source rows."""
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(35)
    weights = gh_w / np.sum(gh_w)
    p_cond = expit(ETA0_ALL[:, None] + 0.9 * gh_x[None, :])
    m_s = p_cond @ weights
    j0 = float(np.mean((p_cond ** 2) @ weights - m_s ** 2))

    var_z = 0.64 * (SIG_ALL ** 2) + 0.36
    sd_z = np.sqrt(var_z)
    v_post = 0.36 / var_z
    sd_post = np.sqrt(v_post)
    z_tilde = sd_z[:, None] * gh_x[None, :]
    mu_post = (0.8 * SIG_ALL[:, None] / var_z[:, None]) * z_tilde
    e_ms2 = np.zeros(len(REAL), dtype=float)
    for q_idx, z_w in enumerate(weights):
        xi_vals = mu_post[:, q_idx : q_idx + 1] + sd_post[:, None] * gh_x[None, :]
        p_grid = expit(ETA0_ALL[:, None] + 0.9 * xi_vals)
        m_s_z = p_grid @ weights
        e_ms2 += z_w * (m_s_z ** 2)
    e_p2 = float(np.mean((p_cond ** 2) @ weights))
    j2 = float(e_p2 - np.mean(e_ms2))
    return {
        "block_null": (0.0, 0.0, 0.0, 0.0),
        "interaction": (j0, 0.0, j2, 0.0),
    }


def generate_block(rng: np.random.Generator, idx: np.ndarray, scenario: str, with_y: bool):
    w = REAL[idx]
    mu = MU_ALL[idx]
    sig = SIG_ALL[idx]
    eta0 = ETA0_ALL[idx]
    xi = rng.standard_normal(len(idx))
    x_cont = mu + sig * xi
    b = rng.integers(0, 2, len(idx))
    z_cont = 0.8 * x_cont + 0.6 * rng.standard_normal(len(idx))
    v_cont = rng.standard_normal(len(idx))
    x = np.column_stack((x_cont, b.astype(float), z_cont, v_cont, w))
    if not with_y:
        return x, None
    prob = expit(eta0) if scenario == "block_null" else expit(eta0 + 0.9 * (2.0 * b - 1.0) * xi)
    y = rng.binomial(1, prob)
    return x, y


def oracle_params(x_eval: np.ndarray, target: int, context: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    w = x_eval[:, 4:]
    u1 = (w[:, IDX_1] - W_MEAN[IDX_1]) / W_SD[IDX_1]
    u2 = (w[:, IDX_2] - W_MEAN[IDX_2]) / W_SD[IDX_2]
    mu = 0.6 * np.sin(u1) + 0.5 * u2
    sig = 0.5 + 0.35 * expit(u1 - u2)
    if target == 3:
        return np.zeros(len(x_eval)), np.ones(len(x_eval))
    if target == 2:
        return 0.8 * x_eval[:, 0], np.full(len(x_eval), 0.6)
    if target == 0 and 2 not in context:
        return mu, sig
    if target == 0 and 2 in context:
        var_z = 0.64 * (sig ** 2) + 0.36
        z_tilde = x_eval[:, 2] - 0.8 * mu
        mu_xi = (0.8 * sig / var_z) * z_tilde
        v_xi = 0.36 / var_z
        return mu + sig * mu_xi, sig * np.sqrt(v_xi)
    raise ValueError((target, context))


def sample_conditional(
    rng: np.random.Generator, x_unlab: np.ndarray, x_eval: np.ndarray, target: int, context: tuple[int, ...], kind: str, k: int
) -> np.ndarray:
    n_eval = len(x_eval)
    if kind == "oracle":
        mu, sd = oracle_params(x_eval, target, context)
        return mu[:, None] + sd[:, None] * rng.standard_normal((n_eval, k))

    ctx_cols = [*context, *range(4, 4 + REAL.shape[1])]
    x_ctx_u = x_unlab[:, ctx_cols]
    y_u = x_unlab[:, target]
    x_ctx_e = x_eval[:, ctx_cols]

    if kind == "linear_homo":
        scaler = StandardScaler().fit(x_ctx_u)
        reg = Ridge(alpha=1.0).fit(scaler.transform(x_ctx_u), y_u)
        resid = y_u - reg.predict(scaler.transform(x_ctx_u))
        sd_hat = float(np.std(resid, ddof=1))
        mu_e = reg.predict(scaler.transform(x_ctx_e))
        return mu_e[:, None] + sd_hat * rng.standard_normal((n_eval, k))

    if kind == "hgbr_hetero":
        n_fit = int(0.8 * len(x_unlab))
        reg_mu = HistGradientBoostingRegressor(max_iter=100, random_state=0).fit(x_ctx_u[:n_fit], y_u[:n_fit])
        r_cal = y_u[n_fit:] - reg_mu.predict(x_ctx_u[n_fit:])
        r_tr = y_u[:n_fit] - reg_mu.predict(x_ctx_u[:n_fit])
        reg_lv = HistGradientBoostingRegressor(max_iter=60, random_state=1).fit(x_ctx_u[:n_fit], np.log(r_tr ** 2 + 1e-4))
        s_cal = np.exp(0.5 * np.clip(reg_lv.predict(x_ctx_u[n_fit:]), -10.0, 6.0))
        std_res = r_cal / np.maximum(s_cal, 1e-3)
        std_res = std_res - np.mean(std_res)

        mu_e = reg_mu.predict(x_ctx_e)
        s_e = np.exp(0.5 * np.clip(reg_lv.predict(x_ctx_e), -10.0, 6.0))
        draws_res = rng.choice(std_res, size=(n_eval, k), replace=True)
        return mu_e[:, None] + s_e[:, None] * draws_res

    raise ValueError(kind)


def mean_z(diffs: np.ndarray) -> float:
    m = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
    if se < 1e-14:
        return 1.0 if m <= 1e-14 else 0.0
    return float(norm.sf(m / se))


def holm(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    rej = np.zeros(len(pvals), dtype=bool)
    for pos, idx in enumerate(np.argsort(pvals)):
        if pvals[idx] > alpha / (len(pvals) - pos):
            break
        rej[idx] = True
    return rej


def evaluate(task: tuple[int, int, int, int, dict]) -> list[dict]:
    cfg_idx, dataset, seed_root, k, truths = task
    scenario, kind = CONFIGS[cfg_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, cfg_idx, dataset]))

    picked = rng.choice(len(REAL), size=UNLABELED_N + EVAL_N, replace=False)
    idx_unlab, idx_eval = picked[:UNLABELED_N], picked[UNLABELED_N:]
    assert len(np.intersect1d(idx_unlab, idx_eval)) == 0

    x_unlab, _ = generate_block(rng, idx_unlab, scenario, with_y=False)
    x_eval, y_eval = generate_block(rng, idx_eval, scenario, with_y=True)
    order = rng.permutation(EVAL_N)
    train, test = order[: EVAL_N // 2], order[EVAL_N // 2 :]
    y_tr, y_te = y_eval[train], y_eval[test]
    known = truths[scenario]

    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    for entry, (target, context) in enumerate(ENTRIES):
        ctx_cols = [*context, *range(4, 4 + REAL.shape[1])]
        xs_tr = x_eval[train][:, ctx_cols]
        xs_te = x_eval[test][:, ctx_cols]
        c_tr = x_eval[train, target]
        c_te = x_eval[test, target]

        red_cache = PairwiseContextCache(xs_tr[:, :-1], xs_te[:, :-1], y_tr)
        p_red_te, _ = red_cache.fit_predict_test(xs_tr[:, -1], xs_te[:, -1])

        cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
        pred_orig, _ = cache.fit_and_callable(c_tr, c_te)
        loss_orig = (y_te - pred_orig(c_te)) ** 2
        risk_orig = float(np.mean(loss_orig))

        loco_diff = (y_te - p_red_te) ** 2 - loss_orig
        pvalues[2, entry] = mean_z(loco_diff)

        draws = sample_conditional(rng, x_unlab, x_eval, target, context, kind, k)
        w_refit = 0
        w_hrt = 0
        for draw_idx in range(k):
            d_tr = draws[train, draw_idx]
            d_te = draws[test, draw_idx]
            p_ref_te, _ = cache.fit_predict_test(d_tr, d_te)
            r_ref = float(np.mean((y_te - p_ref_te) ** 2))
            r_hrt = float(np.mean((y_te - pred_orig(d_te)) ** 2))
            w_refit += r_ref <= risk_orig + 1e-14
            w_hrt += r_hrt <= risk_orig + 1e-14

        pvalues[0, entry] = (1 + w_refit) / (k + 1)
        pvalues[1, entry] = (1 + w_hrt) / (k + 1)

    recs = []
    for m_idx, m_name in enumerate(METHODS):
        decs = holm(pvalues[m_idx])
        for entry, (target, _) in enumerate(ENTRIES):
            recs.append(
                dict(
                    config=cfg_idx,
                    scenario=scenario,
                    sampler=kind,
                    learner="pairs_l1",
                    n=EVAL_N,
                    dataset=dataset,
                    method=m_name,
                    entry=entry,
                    target=target,
                    J=known[entry],
                    is_null=known[entry] == 0.0,
                    p_value=float(pvalues[m_idx, entry]),
                    holm_reject=int(decs[entry]),
                )
            )
    return recs


def summarize(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    alpha_b = 0.05 / 6.0
    rows = []
    for (cfg, method), sub in df.groupby(["config", "method"]):
        n_ds = sub["dataset"].nunique()
        errs = int(sub[sub["is_null"]].groupby("dataset")["holm_reject"].max().sum())
        fwer_up = 1.0 if errs == n_ds else float(beta.ppf(1.0 - alpha_b, errs + 1, n_ds - errs))
        rej = sub.groupby("entry")["holm_reject"].mean()
        hits0 = int(sub[sub["entry"] == 0]["holm_reject"].sum())
        pow0_lo = 0.0 if hits0 == 0 else float(beta.ppf(alpha_b, hits0, n_ds - hits0 + 1))
        rows.append(
            dict(
                config=cfg,
                scenario=sub["scenario"].iloc[0],
                sampler=sub["sampler"].iloc[0],
                learner="pairs_l1",
                method=method,
                datasets=n_ds,
                null_errors=errs,
                fwer=errs / n_ds,
                fwer_upper=fwer_up,
                power_entry0=float(rej.get(0, np.nan)),
                power0_lower=pow0_lo,
                reject_entry1=float(rej.get(1, np.nan)),
                reject_entry2=float(rej.get(2, np.nan)),
                reject_entry3=float(rej.get(3, np.nan)),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "summary.csv", index=False)
    print(out.to_string(index=False), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--replacements", type=int, default=79)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    truths = compute_exact_truths()
    n_reps = 20 if args.smoke else args.replicates
    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tasks = [(c, d, SEED_EVAL, args.replacements, truths) for c in range(len(CONFIGS)) for d in range(n_reps)]
    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rows in enumerate(pool.map(evaluate, tasks)):
            recs.extend(rows)
            if (idx + 1) % 300 == 0:
                print(f"Completed {idx + 1}/{len(tasks)} in {time.perf_counter() - t0:.1f}s", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(out_dir / "decisions.csv.gz", index=False, compression="gzip")
    summarize(df, out_dir)
    manifest = {
        "seed_eval": SEED_EVAL,
        "learner": "pairs_l1",
        "replicates": n_reps,
        "K": args.replacements,
        "truths": truths,
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
