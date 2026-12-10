"""Stage E2-disjoint: conditional rank test on 30,000-row Credit Default sampled strictly without replacement."""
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
from sklearn.linear_model import LogisticRegression

from fast_pairwise import PairwiseContextCache

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_default.csv.gz"
DEFAULT_OUT = ROOT / "runs" / "e2_disjoint"
SEED_ROOT = 202612102

_DF = pd.read_csv(DATA_PATH)
REAL = _DF.drop(columns=["target"]).to_numpy(dtype=np.float64)
W_MEAN = REAL.mean(axis=0)
W_SD = REAL.std(axis=0)
# Continuous correlated covariates: x1 (col 0, LIMIT_BAL) and x12 (col 11, BILL_AMT1)
IDX_A, IDX_B = 0, 11
MEDIAN_B = float(np.median(REAL[:, IDX_B]))
GAMMA = 0.8
UNLABELED_N = 5000
EVAL_N = 512
Q_NOISE = 0.2

CONFIGS = (
    ("block_null", "well"),
    ("xor_noisy", "well"),
    ("xor_noisy", "misspec"),
)
# 0=A, 1=B, 2=Z, 3=V; real covariates W sit at columns 4..26 (23 columns)
ENTRIES = ((0, (1,)), (2, (0, 1)), (0, (1, 2)), (3, (0, 1, 2)))
METHODS = (
    "conditional_refit_rank",
    "hrt_rank",
    "loco_holdout_z",
    "cpi_sampler_holdout_z",
)


def u_of_w(w: np.ndarray) -> np.ndarray:
    return ((w[:, IDX_A] - W_MEAN[IDX_A]) / W_SD[IDX_A] + (w[:, IDX_B] - W_MEAN[IDX_B]) / W_SD[IDX_B]) / 2.0


U_ALL = u_of_w(REAL)


def truth(scenario: str) -> tuple[float, float, float, float]:
    if scenario == "block_null":
        return (0.0, 0.0, 0.0, 0.0)
    pa = expit(GAMMA * U_ALL)
    j0 = 0.16 * np.mean(pa * (1.0 - pa))
    total = 0.0
    for z in (0, 1):
        l1 = (1.0 - Q_NOISE) if z == 1 else Q_NOISE
        l0 = Q_NOISE if z == 1 else (1.0 - Q_NOISE)
        pz = pa * l1 + (1.0 - pa) * l0
        post = pa * l1 / pz
        total = total + pz * post * (1.0 - post)
    j2 = 0.16 * np.mean(total)
    return (float(j0), 0.0, float(j2), 0.0)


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


def generate_bits_and_y(
    rng: np.random.Generator, w: np.ndarray, u: np.ndarray, scenario: str, with_y: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    n = len(w)
    pa = expit(GAMMA * u)
    a = (rng.random(n) < pa).astype(int)
    b = rng.integers(0, 2, n)
    z = a ^ rng.binomial(1, Q_NOISE, n)
    v = rng.integers(0, 2, n)
    x = np.column_stack((a, b, z, v, w))
    if not with_y:
        return x, None
    mu = 0.5 + 0.1 * (2.0 * (w[:, IDX_B] > MEDIAN_B) - 1.0)
    if scenario != "block_null":
        mu = mu + 0.2 * (2.0 * (a ^ b) - 1.0)
    y = rng.binomial(1, mu)
    return x, y


def design_sampler(x: np.ndarray, context: tuple[int, ...], kind: str) -> np.ndarray:
    bits = x[:, list(context)].astype(float)
    w_b = (x[:, 4 + IDX_B] - W_MEAN[IDX_B]) / W_SD[IDX_B]
    if kind == "misspec":
        return np.column_stack((bits, w_b))
    w_a = (x[:, 4 + IDX_A] - W_MEAN[IDX_A]) / W_SD[IDX_A]
    return np.column_stack((bits, w_a, w_b))


def fit_sampler(x_unlab: np.ndarray, target: int, context: tuple[int, ...], kind: str):
    y = x_unlab[:, target].astype(int)
    if y.min() == y.max():
        c = float(y[0])
        return lambda xx: np.full(len(xx), c)
    feats = design_sampler(x_unlab, context, kind)
    model = LogisticRegression(C=1e6, max_iter=2000)
    model.fit(feats, y)
    return lambda xx: model.predict_proba(design_sampler(xx, context, kind))[:, 1]


def evaluate(task: tuple[int, int, int, int]) -> list[dict]:
    config_idx, dataset, seed_root, k = task
    scenario, kind = CONFIGS[config_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_idx, dataset]))

    picked = rng.choice(len(REAL), size=UNLABELED_N + EVAL_N, replace=False)
    idx_unlab = picked[:UNLABELED_N]
    idx_eval = picked[UNLABELED_N:]
    assert len(np.intersect1d(idx_unlab, idx_eval)) == 0

    x_unlab, _ = generate_bits_and_y(rng, REAL[idx_unlab], U_ALL[idx_unlab], scenario, with_y=False)
    x_eval, y_eval = generate_bits_and_y(rng, REAL[idx_eval], U_ALL[idx_eval], scenario, with_y=True)

    order = rng.permutation(EVAL_N)
    train, test = order[: EVAL_N // 2], order[EVAL_N // 2 :]
    y_tr, y_te = y_eval[train], y_eval[test]
    known = truth(scenario)
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    nonconv = 0

    for entry, (target, context) in enumerate(ENTRIES):
        ctx_cols = [*context, *range(4, 4 + REAL.shape[1])]
        xs_tr = x_eval[train][:, ctx_cols]
        xs_te = x_eval[test][:, ctx_cols]
        c_tr = x_eval[train, target].astype(float)
        c_te = x_eval[test, target].astype(float)

        # Reduced fit for LOCO: fit on xs_tr[:-1] with xs_tr[-1] as target column in cache
        red_cache = PairwiseContextCache(xs_tr[:, :-1], xs_te[:, :-1], y_tr)
        p_red_te, ok = red_cache.fit_predict_test(xs_tr[:, -1], xs_te[:, -1])
        nonconv += int(not ok)

        # Full context cache for original + K conditional refits
        cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
        pred_orig, ok = cache.fit_and_callable(c_tr, c_te)
        nonconv += int(not ok)
        loss_orig = (y_te - pred_orig(c_te)) ** 2
        risk_orig = float(np.mean(loss_orig))

        loco_diff = (y_te - p_red_te) ** 2 - loss_orig
        pvalues[2, entry] = mean_z(loco_diff)

        prob = fit_sampler(x_unlab, target, context, kind)(x_eval)
        draws = rng.binomial(1, prob[:, None], size=(EVAL_N, k)).astype(float)

        w_refit = 0
        w_hrt = 0
        cpi_diffs = []
        for draw_idx in range(k):
            d_tr = draws[train, draw_idx]
            d_te = draws[test, draw_idx]
            p_ref_te, ok = cache.fit_predict_test(d_tr, d_te)
            nonconv += int(not ok)
            loss_hrt = (y_te - pred_orig(d_te)) ** 2
            risk_refit = float(np.mean((y_te - p_ref_te) ** 2))
            risk_hrt = float(np.mean(loss_hrt))
            w_refit += risk_refit <= risk_orig + 1e-14
            w_hrt += risk_hrt <= risk_orig + 1e-14
            if draw_idx < 20:
                cpi_diffs.append(loss_hrt - loss_orig)

        pvalues[0, entry] = (1 + w_refit) / (k + 1)
        pvalues[1, entry] = (1 + w_hrt) / (k + 1)
        pvalues[3, entry] = mean_z(np.mean(cpi_diffs, axis=0))

    records = []
    for m_idx, m_name in enumerate(METHODS):
        decs = holm(pvalues[m_idx])
        for entry, (target, _) in enumerate(ENTRIES):
            records.append(
                dict(
                    config=config_idx,
                    scenario=scenario,
                    sampler=kind,
                    n=EVAL_N,
                    unlabeled_n=UNLABELED_N,
                    dataset=dataset,
                    method=m_name,
                    entry=entry,
                    target=target,
                    J=known[entry],
                    is_null=known[entry] == 0.0,
                    p_value=float(pvalues[m_idx, entry]),
                    holm_reject=int(decs[entry]),
                    nonconverged_fits=nonconv,
                )
            )
    return records


def summarize(output: Path) -> pd.DataFrame:
    df = pd.read_csv(output / "decisions.csv.gz")
    alpha_bound = 0.05 / 5.0
    rows = []
    for (config_idx, method), sub in df.groupby(["config", "method"]):
        n_ds = sub["dataset"].nunique()
        null_any = sub[sub["is_null"]].groupby("dataset")["holm_reject"].max()
        errs = int(null_any.sum())
        fwer_upper = 1.0 if errs == n_ds else float(beta.ppf(1.0 - alpha_bound, errs + 1, n_ds - errs))
        rej = sub.groupby("entry")["holm_reject"].mean()
        hits0 = int(sub[sub["entry"] == 0]["holm_reject"].sum())
        pow0_lower = 0.0 if hits0 == 0 else float(beta.ppf(alpha_bound, hits0, n_ds - hits0 + 1))
        rows.append(
            dict(
                config=config_idx,
                scenario=sub["scenario"].iloc[0],
                sampler=sub["sampler"].iloc[0],
                method=method,
                datasets=n_ds,
                null_errors=errs,
                fwer=errs / n_ds,
                fwer_upper=fwer_upper,
                power_entry0=float(rej.get(0, np.nan)),
                power0_lower=pow0_lower,
                reject_entry1=float(rej.get(1, np.nan)),
                reject_entry2=float(rej.get(2, np.nan)),
                reject_entry3=float(rej.get(3, np.nan)),
            )
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(output / "summary.csv", index=False)
    print(out_df.to_string(index=False), flush=True)
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--replacements", type=int, default=79)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    n_reps = 20 if args.smoke else args.replicates
    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tasks = [(c, d, SEED_ROOT, args.replacements) for c in range(len(CONFIGS)) for d in range(n_reps)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rows in enumerate(pool.map(evaluate, tasks)):
            records.extend(rows)
            if (idx + 1) % 300 == 0:
                print(f"Completed {idx + 1}/{len(tasks)} in {time.perf_counter() - t0:.1f}s", flush=True)

    pd.DataFrame(records).to_csv(out_dir / "decisions.csv.gz", index=False, compression="gzip")
    summarize(out_dir)

    manifest = {
        "seed_root": SEED_ROOT,
        "replicates": n_reps,
        "K": args.replacements,
        "unlabeled_n": UNLABELED_N,
        "eval_n": EVAL_N,
        "source_rows": int(len(REAL)),
        "sampling": "without_replacement_disjoint",
        "truths": {str(c): truth(CONFIGS[c][0]) for c in range(len(CONFIGS))},
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Finished in {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
