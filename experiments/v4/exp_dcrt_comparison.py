"""Step 5B: Paired power & runtime comparison of CRT refit, HRT, d0-CRT, dI-CRT, and target-interaction dCRT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH_DIR))
import benchmark as base  # noqa: E402
import benchmark_e2 as e2  # noqa: E402
import benchmark_e3 as e3  # noqa: E402
from fast_pairwise import PairwiseContextCache  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "runs" / "dcrt_comparison"
SEED_ROOT = 202612105

CONFIGS = (
    ("global_null", 512, "none", "pairs_l1"),
    ("interaction", 512, "xor", "pairs_l1"),
    ("interaction", 256, "xor", "pairs_l1"),
    ("global_null", 512, "none", "boost"),
    ("interaction", 512, "threshold", "boost"),
    ("interaction", 256, "threshold", "boost"),
)
ENTRIES = e2.ENTRIES
METHODS = ("CRT_refit", "HRT", "d0_CRT", "dI_CRT", "d_pair_CRT")


def fit_distill_y(learner: str, xs_tr: np.ndarray, y_tr: np.ndarray):
    if y_tr.min() == y_tr.max():
        c = float(y_tr[0])
        return lambda x: np.full(len(x), c)
    if learner == "pairs_l1":
        # Fit pairwise L1 on X_S using PairwiseContextCache on (xs_tr[:, :-1], xs_tr[:, -1])
        cache = PairwiseContextCache(xs_tr[:, :-1], xs_tr[:, :-1], y_tr)
        pred_fn, _ = cache.fit_and_callable(xs_tr[:, -1], xs_tr[:, -1])
        # Build full evaluator for arbitrary xs_te
        from sklearn.preprocessing import PolynomialFeatures
        scaler = StandardScaler().fit(xs_tr)
        expand = PolynomialFeatures(degree=2, include_bias=False)
        model = LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear", max_iter=2000, tol=1e-6, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(expand.fit_transform(scaler.transform(xs_tr)), y_tr)
        return lambda x: model.predict_proba(expand.transform(scaler.transform(x)))[:, 1]
    if learner == "boost":
        m = HistGradientBoostingClassifier(max_iter=30, max_depth=4, random_state=0).fit(xs_tr, y_tr)
        return lambda x: m.predict_proba(x)[:, 1]
    raise ValueError(learner)


def fit_boost(x_tr: np.ndarray, y_tr: np.ndarray):
    if y_tr.min() == y_tr.max():
        c = float(y_tr[0])
        return lambda x: np.full(len(x), c)
    m = HistGradientBoostingClassifier(max_iter=30, max_depth=4, random_state=0).fit(x_tr, y_tr)
    return lambda x: m.predict_proba(x)[:, 1]


def fit_di_logistic(xj_tr: np.ndarray, m_tr: np.ndarray, y_tr: np.ndarray):
    if y_tr.min() == y_tr.max():
        c = float(y_tr[0])
        return lambda xj, m: np.full(len(xj), c)
    feat_tr = np.column_stack((xj_tr, m_tr, xj_tr * m_tr))
    model = LogisticRegression(C=10.0, max_iter=1000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(feat_tr, y_tr)
    return lambda xj, m: model.predict_proba(np.column_stack((xj, m, xj * m)))[:, 1]


def fit_dpair_logistic(xj_tr: np.ndarray, m_tr: np.ndarray, xs_std_tr: np.ndarray, y_tr: np.ndarray):
    if y_tr.min() == y_tr.max():
        c = float(y_tr[0])
        return lambda xj, m, xs_std: np.full(len(xj), c)
    feat_tr = np.column_stack((m_tr, xj_tr, xj_tr[:, None] * xs_std_tr))
    model = LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear", max_iter=1000, tol=1e-6, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(feat_tr, y_tr)
    return lambda xj, m, xs_std: model.predict_proba(np.column_stack((m, xj, xj[:, None] * xs_std)))[:, 1]


def evaluate(task: tuple[int, int, int, int]) -> list[dict]:
    cfg_idx, dataset, seed_root, k = task
    scenario, n, form, learner = CONFIGS[cfg_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, cfg_idx, dataset]))
    x, y = e3.generate(rng, scenario, n, 0.2, form)
    known = e3.truth(scenario, 0.2, form)
    order = rng.permutation(n)
    train, test = order[: n // 2], order[n // 2 :]
    y_tr, y_te = y[train], y[test]

    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    times_ms = np.zeros(len(METHODS), dtype=float)

    for entry, (target, context) in enumerate(ENTRIES):
        ctx_cols = [*context, *range(4, 34)]
        xs_tr = x[train][:, ctx_cols]
        xs_te = x[test][:, ctx_cols]
        c_tr = x[train, target].astype(float)
        c_te = x[test, target].astype(float)
        prob = e2.oracle_prob(x, 0.2, target, context)
        draws = rng.binomial(1, prob[:, None], size=(n, k)).astype(float)

        # 1. Original fit
        t_start = time.perf_counter()
        if learner == "pairs_l1":
            cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
            pred_orig_c, _ = cache.fit_and_callable(c_tr, c_te)
            p_orig_te = pred_orig_c(c_te)
        else:
            orig_tr = np.column_stack((xs_tr, c_tr))
            orig_te = np.column_stack((xs_te, c_te))
            pred_orig_b = fit_boost(orig_tr, y_tr)
            p_orig_te = pred_orig_b(orig_te)
        r0_full = float(np.mean((y_te - p_orig_te) ** 2))
        t_orig_fit = time.perf_counter() - t_start

        # 2. Distill Y on X_S once
        t_start = time.perf_counter()
        pred_s = fit_distill_y(learner, xs_tr, y_tr)
        m_tr = pred_s(xs_tr)
        m_te = pred_s(xs_te)
        scaler_s = StandardScaler().fit(xs_tr)
        xs_std_tr = scaler_s.transform(xs_tr)
        xs_std_te = scaler_s.transform(xs_te)
        t_distill = time.perf_counter() - t_start

        # CRT_refit
        t_start = time.perf_counter()
        w_crt = 0
        if learner == "pairs_l1":
            for draw_idx in range(k):
                p_c_te, _ = cache.fit_predict_test(draws[train, draw_idx], draws[test, draw_idx])
                rc = float(np.mean((y_te - p_c_te) ** 2))
                w_crt += rc <= r0_full + 1e-14
        else:
            cand_tr = np.column_stack((xs_tr, c_tr))
            cand_te = np.column_stack((xs_te, c_te))
            for draw_idx in range(k):
                cand_tr[:, -1] = draws[train, draw_idx]
                cand_te[:, -1] = draws[test, draw_idx]
                p_c = fit_boost(cand_tr, y_tr)
                rc = float(np.mean((y_te - p_c(cand_te)) ** 2))
                w_crt += rc <= r0_full + 1e-14
        times_ms[0] += (t_orig_fit + (time.perf_counter() - t_start)) * 1000.0
        pvalues[0, entry] = (1 + w_crt) / (k + 1)

        # HRT
        t_start = time.perf_counter()
        w_hrt = 0
        if learner == "pairs_l1":
            for draw_idx in range(k):
                rh = float(np.mean((y_te - pred_orig_c(draws[test, draw_idx])) ** 2))
                w_hrt += rh <= r0_full + 1e-14
        else:
            cand_te = np.column_stack((xs_te, c_te))
            for draw_idx in range(k):
                cand_te[:, -1] = draws[test, draw_idx]
                rh = float(np.mean((y_te - pred_orig_b(cand_te)) ** 2))
                w_hrt += rh <= r0_full + 1e-14
        times_ms[1] += (t_orig_fit + (time.perf_counter() - t_start)) * 1000.0
        pvalues[1, entry] = (1 + w_hrt) / (k + 1)

        # d0_CRT
        t_start = time.perf_counter()
        ry_te = y_te - m_te
        rx_obs = c_te - prob[test]
        stat0 = abs(float(np.dot(rx_obs, ry_te)))
        rx_draws = draws[test] - prob[test, None]
        stats_draws = np.abs(rx_draws.T @ ry_te)
        w_d0 = int(np.sum(stats_draws >= stat0 - 1e-14))
        times_ms[2] += (t_distill + (time.perf_counter() - t_start)) * 1000.0
        pvalues[2, entry] = (1 + w_d0) / (k + 1)

        # dI_CRT
        t_start = time.perf_counter()
        pred_di0 = fit_di_logistic(c_tr, m_tr, y_tr)
        r0_di = float(np.mean((y_te - pred_di0(c_te, m_te)) ** 2))
        w_di = 0
        for draw_idx in range(k):
            p_di = fit_di_logistic(draws[train, draw_idx], m_tr, y_tr)
            r_di = float(np.mean((y_te - p_di(draws[test, draw_idx], m_te)) ** 2))
            w_di += r_di <= r0_di + 1e-14
        times_ms[3] += (t_distill + (time.perf_counter() - t_start)) * 1000.0
        pvalues[3, entry] = (1 + w_di) / (k + 1)

        # d_pair_CRT
        t_start = time.perf_counter()
        pred_dp0 = fit_dpair_logistic(c_tr, m_tr, xs_std_tr, y_tr)
        r0_dp = float(np.mean((y_te - pred_dp0(c_te, m_te, xs_std_te)) ** 2))
        w_dp = 0
        for draw_idx in range(k):
            p_dp = fit_dpair_logistic(draws[train, draw_idx], m_tr, xs_std_tr, y_tr)
            r_dp = float(np.mean((y_te - p_dp(draws[test, draw_idx], m_te, xs_std_te)) ** 2))
            w_dp += r_dp <= r0_dp + 1e-14
        times_ms[4] += (t_distill + (time.perf_counter() - t_start)) * 1000.0
        pvalues[4, entry] = (1 + w_dp) / (k + 1)

    recs = []
    for m_idx, m_name in enumerate(METHODS):
        decs = base.holm(pvalues[m_idx])
        for entry in range(len(ENTRIES)):
            recs.append(
                dict(
                    config=cfg_idx,
                    scenario=scenario,
                    n=n,
                    form=form,
                    learner=learner,
                    dataset=dataset,
                    method=m_name,
                    entry=entry,
                    J=known[entry],
                    is_null=known[entry] == 0,
                    p_value=float(pvalues[m_idx, entry]),
                    holm_reject=int(decs[entry]),
                    runtime_ms=float(times_ms[m_idx]),
                )
            )
    return recs


def summarize(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for (cfg, method), sub in df.groupby(["config", "method"]):
        n_ds = sub["dataset"].nunique()
        errs = int(sub[sub["is_null"]].groupby("dataset")["holm_reject"].max().sum())
        rej = sub.groupby("entry")["holm_reject"].mean()
        rows.append(
            dict(
                config=cfg,
                scenario=sub["scenario"].iloc[0],
                form=sub["form"].iloc[0],
                n=int(sub["n"].iloc[0]),
                learner=sub["learner"].iloc[0],
                method=method,
                datasets=n_ds,
                fwer=errs / n_ds,
                power_entry0=float(rej.get(0, np.nan)),
                power_entry2=float(rej.get(2, np.nan)),
                mean_ms_per_dataset=float(sub.drop_duplicates("dataset")["runtime_ms"].mean()),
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

    n_reps = 20 if args.smoke else args.replicates
    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tasks = [(c, d, SEED_ROOT, args.replacements) for c in range(len(CONFIGS)) for d in range(n_reps)]
    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rows in enumerate(pool.map(evaluate, tasks)):
            records_chunk = rows
            recs.extend(records_chunk)
            if (idx + 1) % 300 == 0:
                print(f"Completed {idx + 1}/{len(tasks)} in {time.perf_counter() - t0:.1f}s", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(out_dir / "decisions.csv.gz", index=False, compression="gzip")
    summarize(df, out_dir)
    manifest = {
        "seed_root": SEED_ROOT,
        "replicates": n_reps,
        "K": args.replacements,
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
