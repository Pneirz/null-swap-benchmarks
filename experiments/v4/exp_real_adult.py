"""Step 6: Real-data case study on UCI Adult Census Income (45,222 complete rows)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "adult.csv.gz"
DEFAULT_OUT = ROOT / "runs" / "real_adult"
SEED_ROOT = 202612106

ALL_FEATURES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]
NUMERIC_FEATURES = {"age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"}
CATEGORICAL_FEATURES = set(ALL_FEATURES) - NUMERIC_FEATURES

# Prespecified L = 8 entries: (target, context_label, context_cols, sampler_kind)
ENTRIES = [
    (
        "education-num",
        "reduced",
        ["age", "workclass", "occupation", "hours-per-week", "capital-gain", "capital-loss", "sex", "race", "marital-status", "native-country"],
        "multiclass",
    ),
    ("education-num", "full", [c for c in ALL_FEATURES if c != "education-num"], "multiclass"),
    (
        "relationship",
        "reduced",
        ["age", "workclass", "education-num", "occupation", "hours-per-week", "capital-gain", "capital-loss", "sex", "race", "native-country"],
        "multiclass",
    ),
    ("relationship", "full", [c for c in ALL_FEATURES if c != "relationship"], "multiclass"),
    (
        "capital-gain",
        "reduced",
        ["age", "sex", "race", "marital-status", "relationship", "education-num", "native-country"],
        "hurdle_log",
    ),
    ("capital-gain", "full", [c for c in ALL_FEATURES if c != "capital-gain"], "hurdle_log"),
    ("fnlwgt", "reduced", ["age", "sex", "race", "native-country"], "hetero_cont"),
    ("fnlwgt", "full", [c for c in ALL_FEATURES if c != "fnlwgt"], "hetero_cont"),
]


def holm(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    rej = np.zeros(len(pvals), dtype=bool)
    for pos, idx in enumerate(np.argsort(pvals)):
        if pvals[idx] > alpha / (len(pvals) - pos):
            break
        rej[idx] = True
    return rej


def mean_z(diffs: np.ndarray) -> float:
    m = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
    if se < 1e-14:
        return 1.0 if m <= 1e-14 else 0.0
    return float(norm.sf(m / se))


def make_preprocessor(cols: list[str], mode: str):
    num_cols = [c for c in cols if c in NUMERIC_FEATURES]
    cat_cols = [c for c in cols if c in CATEGORICAL_FEATURES]
    transformers = []
    if num_cols:
        if mode == "ohe":
            transformers.append(("num", StandardScaler(), num_cols))
        else:
            transformers.append(("num", "passthrough", num_cols))
    if cat_cols:
        if mode == "ohe":
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
        else:
            transformers.append(
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), cat_cols)
            )
    ct = ColumnTransformer(transformers, remainder="drop")
    cat_mask = [False] * len(num_cols) + [True] * len(cat_cols)
    return ct, cat_mask


def fit_predictor(name: str, df_tr: pd.DataFrame, y_tr: np.ndarray, cols: list[str], seed: int = 0):
    if y_tr.min() == y_tr.max():
        c = float(y_tr[0])
        return lambda d: np.full(len(d), c)

    if name == "l1_logistic":
        ct, _ = make_preprocessor(cols, "ohe")
        X_tr = ct.fit_transform(df_tr[cols])
        model = LogisticRegression(C=0.25, l1_ratio=1.0, solver="liblinear", max_iter=2000, tol=1e-6, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_tr, y_tr)
        return lambda d: model.predict_proba(ct.transform(d[cols]))[:, 1]

    ct, cat_mask = make_preprocessor(cols, "ord")
    X_tr = ct.fit_transform(df_tr[cols])
    if name == "rf300":
        model = RandomForestRegressor(n_estimators=300, max_features="sqrt", min_samples_leaf=5, random_state=seed, n_jobs=1)
        model.fit(X_tr, y_tr)
        return lambda d: model.predict(ct.transform(d[cols]))
    if name == "hgbc":
        model = HistGradientBoostingClassifier(
            max_iter=100,
            categorical_features=cat_mask if any(cat_mask) else None,
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        return lambda d: model.predict_proba(ct.transform(d[cols]))[:, 1]
    raise ValueError(name)


def select_learner(df_sel: pd.DataFrame, y_sel: np.ndarray, cols: list[str], rng: np.random.Generator) -> tuple[str, dict]:
    folds = np.arange(len(df_sel)) % 5
    rng.shuffle(folds)
    scores = {}
    for name in ("l1_logistic", "rf300", "hgbc"):
        errs = []
        for f in range(5):
            tr = folds != f
            te = folds == f
            pred = fit_predictor(name, df_sel.iloc[tr], y_sel[tr], cols, seed=0)
            p_te = pred(df_sel.iloc[te])
            errs.append(float(np.mean((y_sel[te] - p_te) ** 2)))
        scores[name] = float(np.mean(errs))
    chosen = min(scores, key=scores.get)
    return chosen, scores


def fit_and_sample_qj(
    df_unlab: pd.DataFrame,
    df_eval: pd.DataFrame,
    target: str,
    ctx_cols: list[str],
    sampler_kind: str,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Fit Q_j on 16,000 train + 4,000 cal unlabeled rows; return (n_eval, k) draws and OOS diagnostics."""
    n_fit = 16000
    df_fit = df_unlab.iloc[:n_fit]
    df_cal = df_unlab.iloc[n_fit:]

    ct, cat_mask = make_preprocessor(ctx_cols, "ord")
    X_fit = ct.fit_transform(df_fit[ctx_cols])
    X_cal = ct.transform(df_cal[ctx_cols])
    X_ev = ct.transform(df_eval[ctx_cols])
    cat_arg = cat_mask if any(cat_mask) else None

    if sampler_kind == "multiclass":
        y_fit = df_fit[target].to_numpy()
        y_cal = df_cal[target].to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=100, categorical_features=cat_arg, random_state=0)
        clf.fit(X_fit, y_fit)
        p_cal = clf.predict_proba(X_cal)
        acc = float(accuracy_score(y_cal, clf.classes_[np.argmax(p_cal, axis=1)]))
        p_ev = clf.predict_proba(X_ev)
        # Multinomial inverse-CDF draw per row and draw index
        cdf = np.cumsum(p_ev, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((len(df_eval), k))
        idx = (u[:, :, None] > cdf[:, None, :]).sum(axis=2)
        draws = clf.classes_[idx]
        return draws, {"metric": "oos_accuracy", "value": acc}

    if sampler_kind == "hurdle_log":
        y_fit = df_fit[target].to_numpy(dtype=float)
        y_cal = df_cal[target].to_numpy(dtype=float)
        z_fit = (y_fit > 0).astype(int)
        z_cal = (y_cal > 0).astype(int)
        clf = HistGradientBoostingClassifier(max_iter=100, categorical_features=cat_arg, random_state=0).fit(X_fit, z_fit)
        auc = float(roc_auc_score(z_cal, clf.predict_proba(X_cal)[:, 1]))

        pos_fit = y_fit > 0
        pos_cal = y_cal > 0
        reg = HistGradientBoostingRegressor(max_iter=100, categorical_features=cat_arg, random_state=0)
        reg.fit(X_fit[pos_fit], np.log(y_fit[pos_fit]))
        log_cal_pred = reg.predict(X_cal[pos_cal])
        log_res = np.log(y_cal[pos_cal]) - log_cal_pred
        r2_pos = float(r2_score(np.log(y_cal[pos_cal]), log_cal_pred))

        p_pos_ev = clf.predict_proba(X_ev)[:, 1]
        log_mu_ev = reg.predict(X_ev)
        is_pos = rng.random((len(df_eval), k)) < p_pos_ev[:, None]
        res_draws = rng.choice(log_res, size=(len(df_eval), k), replace=True)
        val_pos = np.round(np.exp(np.clip(log_mu_ev[:, None] + res_draws, 0.0, 12.0)))
        draws = np.where(is_pos, val_pos, 0.0)
        return draws, {"metric": "hurdle_auc_and_pos_log_r2", "auc": auc, "pos_log_r2": r2_pos}

    if sampler_kind == "hetero_cont":
        y_fit = df_fit[target].to_numpy(dtype=float)
        y_cal = df_cal[target].to_numpy(dtype=float)
        reg_mu = HistGradientBoostingRegressor(max_iter=100, categorical_features=cat_arg, random_state=0).fit(X_fit, y_fit)
        mu_cal = reg_mu.predict(X_cal)
        r2_val = float(r2_score(y_cal, mu_cal))
        r_fit = y_fit - reg_mu.predict(X_fit)
        reg_lv = HistGradientBoostingRegressor(max_iter=60, categorical_features=cat_arg, random_state=1).fit(
            X_fit, np.log(r_fit ** 2 + 1.0)
        )
        s_cal = np.exp(0.5 * np.clip(reg_lv.predict(X_cal), 0.0, 30.0))
        std_res = (y_cal - mu_cal) / np.maximum(s_cal, 1.0)
        std_res = std_res - np.mean(std_res)

        mu_ev = reg_mu.predict(X_ev)
        s_ev = np.exp(0.5 * np.clip(reg_lv.predict(X_ev), 0.0, 30.0))
        res_draws = rng.choice(std_res, size=(len(df_eval), k), replace=True)
        draws = np.maximum(1000.0, np.round(mu_ev[:, None] + s_ev[:, None] * res_draws))
        return draws, {"metric": "oos_r2", "value": r2_val}

    raise ValueError(sampler_kind)


def run_panel(
    panel_name: str,
    df_unlab: pd.DataFrame,
    df_eval: pd.DataFrame,
    k: int,
    seed: int,
    fixed_learner: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(df_eval)
    perm = rng.permutation(n)
    if fixed_learner is None:
        n_sel = n // 4
        df_sel = df_eval.iloc[perm[:n_sel]].reset_index(drop=True)
        rest = perm[n_sel:]
        df_tr = df_eval.iloc[rest[: len(rest) // 2]].reset_index(drop=True)
        df_te = df_eval.iloc[rest[len(rest) // 2 :]].reset_index(drop=True)
    else:
        df_sel = None
        df_tr = df_eval.iloc[perm[: n // 2]].reset_index(drop=True)
        df_te = df_eval.iloc[perm[n // 2 :]].reset_index(drop=True)

    y_tr = df_tr["target"].to_numpy(dtype=float)
    y_te = df_te["target"].to_numpy(dtype=float)
    df_tr_te = pd.concat([df_tr, df_te], ignore_index=True)
    n_tr = len(df_tr)

    methods = ("loco_z", "marginal_shuffle_rank", "hrt_rank", "crt_refit_rank")
    pvalues = np.zeros((len(methods), len(ENTRIES)))
    contrasts = np.zeros((len(methods), len(ENTRIES)))
    runtimes = {m: 0.0 for m in methods}
    meta_rows = []

    for e_idx, (target, ctx_label, ctx_cols, s_kind) in enumerate(ENTRIES):
        full_cols = [*ctx_cols, target]
        if fixed_learner is None:
            y_sel = df_sel["target"].to_numpy(dtype=float)
            chosen, cv_scores = select_learner(df_sel, y_sel, full_cols, rng)
        else:
            chosen, cv_scores = fixed_learner, {}

        t0 = time.perf_counter()
        pred_orig = fit_predictor(chosen, df_tr, y_tr, full_cols, seed=e_idx)
        loss_orig = (y_te - pred_orig(df_te)) ** 2
        r0 = float(np.mean(loss_orig))
        t_orig = time.perf_counter() - t0

        # LOCO
        t0 = time.perf_counter()
        pred_red = fit_predictor(chosen, df_tr, y_tr, ctx_cols, seed=e_idx)
        loco_diffs = (y_te - pred_red(df_te)) ** 2 - loss_orig
        pvalues[0, e_idx] = mean_z(loco_diffs)
        contrasts[0, e_idx] = float(np.mean(loco_diffs))
        runtimes["loco_z"] += t_orig + (time.perf_counter() - t0)

        # Conditional Q_j draws
        draws_all, qj_diag = fit_and_sample_qj(df_unlab, df_tr_te, target, ctx_cols, s_kind, k, rng)

        # Marginal shuffle rank
        t0 = time.perf_counter()
        w_marg = 0
        marg_risks = []
        cand_tr = df_tr.copy()
        cand_te = df_te.copy()
        full_vals = df_tr_te[target].to_numpy()
        for d_idx in range(k):
            shuf = rng.permutation(full_vals)
            cand_tr[target] = shuf[:n_tr]
            cand_te[target] = shuf[n_tr:]
            pred_m = fit_predictor(chosen, cand_tr, y_tr, full_cols, seed=e_idx)
            rm = float(np.mean((y_te - pred_m(cand_te)) ** 2))
            marg_risks.append(rm)
            w_marg += rm <= r0 + 1e-14
        pvalues[1, e_idx] = (1 + w_marg) / (k + 1)
        contrasts[1, e_idx] = float(np.mean(marg_risks) - r0)
        runtimes["marginal_shuffle_rank"] += t_orig + (time.perf_counter() - t0)

        # HRT (1 fit) vs CRT Refit (K+1 fits) on identical conditional draws
        t_hrt = t_orig
        t_crt = t_orig
        w_hrt = 0
        w_crt = 0
        ties_hrt = 0
        hrt_risks = []
        crt_risks = []
        for d_idx in range(k):
            cand_tr[target] = draws_all[:n_tr, d_idx]
            cand_te[target] = draws_all[n_tr:, d_idx]

            th0 = time.perf_counter()
            rh = float(np.mean((y_te - pred_orig(cand_te)) ** 2))
            t_hrt += time.perf_counter() - th0
            hrt_risks.append(rh)
            w_hrt += rh <= r0 + 1e-14
            ties_hrt += abs(rh - r0) <= 1e-14

            tc0 = time.perf_counter()
            pred_c = fit_predictor(chosen, cand_tr, y_tr, full_cols, seed=e_idx)
            rc = float(np.mean((y_te - pred_c(cand_te)) ** 2))
            t_crt += time.perf_counter() - tc0
            crt_risks.append(rc)
            w_crt += rc <= r0 + 1e-14

        pvalues[2, e_idx] = (1 + w_hrt) / (k + 1)
        contrasts[2, e_idx] = float(np.mean(hrt_risks) - r0)
        pvalues[3, e_idx] = (1 + w_crt) / (k + 1)
        contrasts[3, e_idx] = float(np.mean(crt_risks) - r0)
        runtimes["hrt_rank"] += t_hrt
        runtimes["crt_refit_rank"] += t_crt

        meta_rows.append(
            dict(
                panel=panel_name,
                entry=e_idx,
                target=target,
                context=ctx_label,
                chosen=chosen,
                r0_brier=r0,
                hrt_tie_rate=ties_hrt / k,
                qj_diag=json.dumps(qj_diag),
                cv_scores=json.dumps(cv_scores),
            )
        )

    out_rows = []
    for m_idx, m_name in enumerate(methods):
        decs = holm(pvalues[m_idx])
        for e_idx, (target, ctx_label, _, _) in enumerate(ENTRIES):
            out_rows.append(
                dict(
                    panel=panel_name,
                    entry=e_idx,
                    target=target,
                    context=ctx_label,
                    chosen=meta_rows[e_idx]["chosen"],
                    method=m_name,
                    p_value=float(pvalues[m_idx, e_idx]),
                    holm_reject=int(decs[e_idx]),
                    contrast=float(contrasts[m_idx, e_idx]),
                    hrt_tie_rate=meta_rows[e_idx]["hrt_tie_rate"] if m_name == "hrt_rank" else np.nan,
                    method_seconds=float(runtimes[m_name]),
                )
            )
    return pd.DataFrame(out_rows), pd.DataFrame(meta_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--replacements", type=int, default=199)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    k = 19 if args.smoke else args.replacements
    t0 = time.perf_counter()

    df = pd.read_csv(DATA_PATH)
    rng = np.random.default_rng(SEED_ROOT)
    perm = rng.permutation(len(df))
    df_unlab = df.iloc[perm[:20000]].drop(columns=["target"]).reset_index(drop=True)
    df_primary = df.iloc[perm[20000:22000]].reset_index(drop=True)
    df_small = df.iloc[perm[22000:22512]].reset_index(drop=True)

    res_prim, meta_prim = run_panel("primary_N2000_chosen", df_unlab, df_primary, k, SEED_ROOT + 1, fixed_learner=None)
    res_small, meta_small = run_panel("small_N512_l1", df_unlab, df_small, k, SEED_ROOT + 2, fixed_learner="l1_logistic")

    res_all = pd.concat([res_prim, res_small], ignore_index=True)
    meta_all = pd.concat([meta_prim, meta_small], ignore_index=True)
    res_all.to_csv(out_dir / "adult_results.csv", index=False)
    meta_all.to_csv(out_dir / "adult_meta.csv", index=False)

    print("=== Primary Panel (N=2000, Step 2 chosen learner) ===")
    piv = res_prim.pivot(index=["entry", "target", "context", "chosen"], columns="method", values="p_value")
    print(piv.to_string())
    print("\n=== Holm Rejections (Primary N=2000) ===")
    piv_r = res_prim.pivot(index=["entry", "target", "context"], columns="method", values="holm_reject")
    print(piv_r.to_string())
    print("\n=== Runtimes (seconds) ===")
    print(res_all.groupby(["panel", "method"])["method_seconds"].first().to_string())
    print("\n=== Q_j Diagnostics ===")
    print(meta_prim[["entry", "target", "context", "chosen", "r0_brier", "hrt_tie_rate", "qj_diag"]].to_string(index=False))

    manifest = {
        "seed_root": SEED_ROOT,
        "K": k,
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone in {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
