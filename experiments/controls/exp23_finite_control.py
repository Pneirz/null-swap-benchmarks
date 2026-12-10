"""Matched LOCO/null-swap experiments with known finite null distributions."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t as student_t
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from contextual_audit_core import sha256_file, stable_seed, write_json

VERSION = "nullswap-finite-control-v1"
ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments" / "protocol" / "finite_control_v1.md"
METRICS = (
    "G", "delta", "epsilon", "test_G", "test_delta", "test_epsilon",
    "reference_G", "reference_delta", "reference_epsilon", "delta_minus_J",
    "G_scaled", "delta_scaled", "epsilon_scaled", "null_pair_gap",
    "excess_full", "excess_context", "excess_null", "xor_learned",
    "xor_null", "xor_truth", "risk_original", "risk_context", "risk_null",
)


def cases(suite):
    """Return the fixed design; no result-dependent scenario selection."""
    if suite == "gaussian":
        return [dict(case=f"ols_n{n}_d{d}_b{b:g}", family="gaussian",
                     learner="ols", n=n, d=d, b=b, unit="coordinate")
                for n, d, b in [(64, 4, 0), (64, 4, .2), (64, 48, 0),
                                (64, 48, .2), (64, 48, 1), (256, 48, .2)]]
    if suite == "noise":
        return [dict(case=f"noise_snr{snr:g}_q{q}_{unit}_{learner}",
                     family="noise", learner=learner, n=100, q=q,
                     snr=snr, unit=unit)
                for snr in (.1, 1.) for q, unit in ((1, "coordinate"),
                    (16, "coordinate"), (16, "block"))
                for learner in ("bagging", "rf_sqrt")]
    if suite == "xor":
        return [dict(case=f"{family}_n{n}_k{k}_{learner}_{context}",
                     family=family, learner=learner, n=n, k=k, c=c,
                     context=context, unit="coordinate")
                for family, c in (("xor", 0.), ("mixed_xor", .25))
                for n, k in ((128, 0), (128, 64), (512, 64))
                for learner in ("logistic", "rf", "rf_pair")
                for context in ("pair", "expanded")]
    raise ValueError(suite)


def replace_known_independent(X, targets, seed, distribution):
    """Resample only queried coordinates, without changing n or the context."""
    targets = tuple(targets)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Expected distinct target indices")
    if min(targets) < 0 or max(targets) >= X.shape[1]:
        raise ValueError("Target outside the input domain")
    rng = np.random.default_rng(seed)
    z = X.copy()
    shape = (len(X), len(targets))
    if distribution == "normal":
        z[:, targets] = rng.standard_normal(shape)
    elif distribution == "uniform":
        z[:, targets] = rng.uniform(-1, 1, size=shape)
    else:
        raise ValueError(distribution)
    return z


def contrasts(rs, rf, rn, prefix=""):
    values = {prefix + "G": float(rs - rf), prefix + "delta": float(rn - rf),
              prefix + "epsilon": float(rs - rn)}
    if abs(values[prefix + "G"] - values[prefix + "delta"]
           - values[prefix + "epsilon"]) > 1e-10:
        raise AssertionError("Risk decomposition failed")
    return values


def ols_reference(n, d, b, sigma2=1.):
    if n <= d + 3 or d < 2 or sigma2 <= 0:
        raise ValueError("Require d>=2, n>d+3 and positive residual variance")
    rf = sigma2 * (n - 1) / (n - d - 1)
    rs = (sigma2 + b*b) * (n - 1) / (n - d)
    rn = (sigma2 + b*b) * (n - 1) / (n - d - 1)
    return {"J": b*b, "risk_original": rf, "risk_context": rs,
            "risk_null": rn, **contrasts(rs, rf, rn)}


def gaussian_sample(n, d, b, rng):
    # The same underlying target/signal/label draw survives a change in d or b.
    master = rng.standard_normal((n, 48))
    X = master[:, [0, *range(2, d), 1]]
    y = master[:, 0] + b * master[:, 1] + rng.standard_normal(n)
    beta = np.zeros(d)
    beta[0], beta[-1] = 1., b
    return X, y, beta


def gaussian_trial(case, dataset, args):
    n, d, b = case["n"], case["d"], case["b"]
    seed = stable_seed(args.seed, args.namespace, "gaussian", n, dataset)
    rng = lambda label: np.random.default_rng(stable_seed(seed, label))
    X, y, beta = gaussian_sample(n, d, b, rng("train"))
    Xt, yt, _ = gaussian_sample(args.n_test, d, b, rng("test"))
    af = np.linalg.lstsq(X, y, rcond=None)[0]
    ac = np.r_[np.linalg.lstsq(X[:, :-1], y, rcond=None)[0], 0.]
    exact = lambda a: float(1. + np.sum((a - beta)**2))
    test = lambda a: float(np.mean((yt - Xt @ a)**2))
    rf, rs, tf, ts = exact(af), exact(ac), test(af), test(ac)
    null = []
    for rep in range(args.null_repeats):
        null_seed = stable_seed(seed, "null", rep)
        z = replace_known_independent(X, (d-1,), null_seed, "normal")
        a0 = np.linalg.lstsq(z, y, rcond=None)[0]
        rn, tn = exact(a0), test(a0)
        null.append(dict(null_repeat=rep, null_seed=null_seed, risk_null=rn,
                         test_risk_null=tn, **contrasts(rs, rf, rn),
                         **contrasts(ts, tf, tn, "test_")))
    rn = float(np.mean([v["risk_null"] for v in null]))
    tn = float(np.mean([v["test_risk_null"] for v in null]))
    row = dict(J=b*b, risk_original=rf, risk_context=rs, risk_null=rn,
               **contrasts(rs, rf, rn), **contrasts(ts, tf, tn, "test_"),
               effective_d=d, n_fit=n, risk_scale=1., reference_kind="exact Gaussian risk")
    row["delta_minus_J"] = row["delta"] - row["J"]
    row["null_pair_gap"] = null[0]["risk_null"] - null[1]["risk_null"]
    return row, null


def model_inputs(X, columns, learner):
    result = X[:, columns]
    if learner == "rf_pair":
        # The same transformation sees only the inputs of the current arm.
        q = (2.*np.logical_xor(X[:, 0] > 0, X[:, 1] > 0)-1
             if 0 in columns and 1 in columns else np.zeros(len(X)))
        result = np.column_stack([result, q])
    return result


def forest_predict(X, y, Xt, columns, learner, seed, n_trees, binary):
    train = model_inputs(X, columns, learner)
    test = model_inputs(Xt, columns, learner)
    if learner == "logistic":
        model = LogisticRegression(C=1., max_iter=2000, random_state=seed)
    else:
        cls = RandomForestClassifier if binary else RandomForestRegressor
        model = cls(n_estimators=n_trees, min_samples_leaf=5 if binary else 1,
                    max_features=1. if learner == "bagging" else "sqrt",
                    bootstrap=True, max_depth=None, random_state=seed, n_jobs=1)
    model.fit(train, y)
    if binary:
        positive = np.flatnonzero(model.classes_ == 1)
        pred = (model.predict_proba(test)[:, positive[0]] if len(positive)
                else np.zeros(len(test)))
    else:
        pred = model.predict(test)
    info = dict(effective_d=train.shape[1], n_fit=len(X))
    if hasattr(model, "estimators_"):
        info.update(mtry=int(model.estimators_[0].max_features_),
                    mean_depth=float(np.mean([m.get_depth() for m in model.estimators_])),
                    mean_leaves=float(np.mean([m.get_n_leaves() for m in model.estimators_])))
    else:
        info["iterations"] = int(model.n_iter_.max())
        if info["iterations"] >= model.max_iter:
            raise RuntimeError("Logistic fit did not converge within the fixed budget")
    return pred, info


def noise_sample(n, snr, rng):
    covariance = .35 ** np.abs(np.arange(5)[:, None] - np.arange(5))
    Xs = rng.standard_normal((n, 5)) @ np.linalg.cholesky(covariance).T
    noise = rng.standard_normal((n, 16))
    signal = Xs.sum(axis=1)
    sigma2 = float(covariance.sum() / snr)
    y = signal + np.sqrt(sigma2)*rng.standard_normal(n)
    return np.column_stack([Xs, noise]), y, signal, sigma2, float(covariance.sum()+sigma2)


def xor_mean(X, columns, c):
    m = np.full(len(X), .5)
    if 0 in columns and 1 in columns:
        m += .2 * (2.*np.logical_xor(X[:, 0] > 0, X[:, 1] > 0) - 1)
    if 2 in columns:
        m += c * (2.*(X[:, 2] > 0) - 1)
    return m


def xor_sample(n, c, rng):
    X = rng.uniform(-1, 1, size=(n, 67))
    m = xor_mean(X, (0, 1, 2), c)
    return X, rng.binomial(1, m), m


def xor_grid(seed, n=256):
    rng = np.random.default_rng(seed)
    base = rng.uniform(-1, 1, size=(n, 67))
    # Matching magnitudes and context across quadrants removes nuisance changes.
    magnitude = rng.uniform(0, 1, size=(n, 2))
    blocks = []
    for s0, s1 in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        z = base.copy()
        z[:, :2] = magnitude * np.array([s0, s1])
        blocks.append(z)
    return np.concatenate(blocks)


def grid_contrast(pred):
    values = pred.reshape(4, -1)
    return float(np.mean((values[1] + values[2] - values[0] - values[3]) / 2))


def forest_trial(case, dataset, args):
    binary = args.suite == "xor"
    family = case["family"]
    # No k, q, context or learner in the data seed: all matched cases share rows.
    seed = stable_seed(args.seed, args.namespace, args.suite, case["n"], dataset)
    rng = lambda label: np.random.default_rng(stable_seed(seed, label))
    if binary:
        X, y, _ = xor_sample(case["n"], case["c"], rng("train"))
        Xt, yt, truth = xor_sample(args.n_test, case["c"], rng("test"))
        columns = ((0, 1) if case["context"] == "pair"
                   else tuple(range(case["k"] + 3)))
        targets = (0,)
        scale, J, law = 1., .04, "uniform"
        conditional_variance = truth*(1-truth)
        grid = xor_grid(stable_seed(seed, "grid"))
        evaluation = np.concatenate([Xt, grid])
    else:
        X, y, _, sigma2, scale = noise_sample(case["n"], case["snr"], rng("train"))
        Xt, yt, truth, _, _ = noise_sample(args.n_test, case["snr"], rng("test"))
        columns = tuple(range(5 + case["q"]))
        targets = ((columns[-1],) if case["unit"] == "coordinate" else tuple(range(5, 21)))
        J, law, conditional_variance = 0., "normal", sigma2
        evaluation = Xt
    context = tuple(v for v in columns if v not in targets)
    learner_seed = stable_seed(seed, "learner", case["learner"])
    fit = lambda z, cols: forest_predict(z, y, evaluation, cols, case["learner"],
                                        learner_seed, args.trees, binary)
    pf, info = fit(X, columns)
    ps, context_info = fit(X, context)
    test_risk = lambda pred: float(np.mean((yt - pred[:args.n_test])**2))
    reference_risk = lambda pred: float(np.mean(conditional_variance +
                                               (truth - pred[:args.n_test])**2))
    rf, rs, bf, bs = test_risk(pf), test_risk(ps), reference_risk(pf), reference_risk(ps)
    null = []
    for rep in range(args.null_repeats):
        null_seed = stable_seed(seed, "null", targets, rep)
        z = replace_known_independent(X, targets, null_seed, law)
        p0, null_info = fit(z, columns)
        if null_info["effective_d"] != info["effective_d"]:
            raise AssertionError("Null changed input dimension")
        rn, bn = test_risk(p0), reference_risk(p0)
        record = dict(null_repeat=rep, null_seed=null_seed, risk_null=rn,
                      reference_risk_null=bn, **contrasts(rs, rf, rn),
                      **contrasts(bs, bf, bn, "reference_"),
                      null_mean_depth=null_info.get("mean_depth", np.nan))
        if binary:
            ms = xor_mean(Xt, context, case["c"])
            record["excess_null"] = float(np.mean((p0[:args.n_test]-ms)**2))
            record["xor_null"] = grid_contrast(p0[args.n_test:])
        null.append(record)
    rn = float(np.mean([v["risk_null"] for v in null]))
    bn = float(np.mean([v["reference_risk_null"] for v in null]))
    row = dict(J=J, risk_original=rf, risk_context=rs, risk_null=rn,
               risk_scale=scale, **contrasts(rs, rf, rn),
               **contrasts(bs, bf, bn, "reference_"), **info,
               context_effective_d=context_info["effective_d"],
               raw_d=len(columns), target_count=len(targets),
               learner_seed=learner_seed,
               reference_kind="test covariates with known conditional outcome law")
    row.update(G_scaled=row["G"]/scale, delta_scaled=row["delta"]/scale,
               epsilon_scaled=row["epsilon"]/scale, delta_minus_J=row["delta"]-J,
               null_pair_gap=null[0]["risk_null"]-null[1]["risk_null"])
    if binary:
        mf, ms = xor_mean(Xt, columns, case["c"]), xor_mean(Xt, context, case["c"])
        row.update(excess_full=float(np.mean((pf[:args.n_test]-mf)**2)),
                   excess_context=float(np.mean((ps[:args.n_test]-ms)**2)),
                   excess_null=float(np.mean([v["excess_null"] for v in null])),
                   xor_learned=grid_contrast(pf[args.n_test:]), xor_truth=.4,
                   xor_null=float(np.mean([v["xor_null"] for v in null])))
    return row, null


def summarize(raw):
    records = []
    for case, frame in raw.groupby("case", sort=False):
        for metric in METRICS:
            if metric not in frame or frame[metric].isna().all():
                continue
            x = frame[metric].dropna().to_numpy()
            se = float(x.std(ddof=1)/np.sqrt(len(x))) if len(x) > 1 else np.nan
            radius = float(student_t.ppf(.975, len(x)-1)*se) if len(x) > 1 else np.nan
            records.append(dict(case=case, family=frame.family.iloc[0],
                                learner=frame.learner.iloc[0], unit=frame.unit.iloc[0],
                                metric=metric, n_datasets=len(x), mean=float(x.mean()),
                                mc_se=se, mc_lower=float(x.mean()-radius),
                                mc_upper=float(x.mean()+radius),
                                J=float(frame.J.iloc[0])))
    return pd.DataFrame(records)


def paired_changes(raw):
    keys = ["family", "n", "k", "learner", "dataset_id"]
    left = raw[raw.context == "pair"].set_index(keys)
    right = raw[raw.context == "expanded"].set_index(keys)
    if not left.index.equals(right.index):
        right = right.reindex(left.index)
    metrics = [v for v in ("G", "delta", "epsilon", "excess_full", "xor_learned",
                            "reference_G", "reference_delta") if v in raw]
    result = (right[metrics] - left[metrics]).reset_index()
    result["case"] = result.apply(lambda r: f"{r.family}_n{r.n}_k{r.k}_{r.learner}_change", axis=1)
    result["unit"], result["J"] = "paired context change", 0.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("gaussian", "noise", "xor"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", type=int)
    parser.add_argument("--null-repeats", type=int)
    parser.add_argument("--n-test", type=int)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026090723)
    parser.add_argument("--namespace", default="finite_control_pilot")
    args = parser.parse_args()
    args.datasets = args.datasets if args.datasets is not None else (1000 if args.suite == "gaussian" else 30)
    args.null_repeats = args.null_repeats if args.null_repeats is not None else (20 if args.suite == "gaussian" else 8)
    args.n_test = args.n_test if args.n_test is not None else (1024 if args.suite == "gaussian" else 4096)
    if min(args.datasets, args.null_repeats, args.n_test, args.trees) < 2:
        raise ValueError("All precision budgets must be at least two")
    design = cases(args.suite)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    source_paths = [Path(__file__), Path(__file__).with_name("contextual_audit_core.py"), PROTOCOL]
    manifest = dict(protocol_version=VERSION, config=config, cases=design,
                    source_sha256={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_paths},
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, platform=platform.platform(), command=sys.argv,
                    analysis="Gaussian exact-expectation check or forest development pilot",
                    uncertainty="Approximate Monte Carlo t intervals across datasets; not simultaneous inference")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "manifest.json", manifest)
    rows, nulls, errors = [], [], []
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        for case in design:
            case_start = time.perf_counter()
            for dataset in range(args.datasets):
                meta = {**case, "dataset_id": dataset}
                try:
                    row, repetitions = (gaussian_trial(case, dataset, args) if args.suite == "gaussian"
                                        else forest_trial(case, dataset, args))
                    rows.append({**meta, **row})
                    nulls.extend({**meta, **r} for r in repetitions)
                except Exception as exc:
                    errors.append({**meta, "error": repr(exc), "traceback": traceback.format_exc()})
                    write_json(args.output_dir / "errors.json", errors)
                    print(f"FAILED {case['case']} dataset {dataset}: {exc}", flush=True)
            pd.DataFrame(rows).to_csv(args.output_dir / "datasets.csv", index=False)
            pd.DataFrame(nulls).to_csv(args.output_dir / "null_draws.csv", index=False)
            print(f"{case['case']}: {args.datasets} attempts in {time.perf_counter()-case_start:.1f}s", flush=True)
    raw = pd.DataFrame(rows)
    if len(raw):
        summarize(raw).to_csv(args.output_dir / "summary.csv", index=False)
    if args.suite == "gaussian":
        pd.DataFrame([{**c, **ols_reference(c['n'], c['d'], c['b'])} for c in design]).to_csv(
            args.output_dir / "analytic_reference.csv", index=False)
    if args.suite == "xor" and not errors:
        changes = paired_changes(raw)
        changes.to_csv(args.output_dir / "context_changes.csv", index=False)
        summarize(changes).to_csv(args.output_dir / "context_change_summary.csv", index=False)
    write_json(args.output_dir / "errors.json", errors)
    write_json(args.output_dir / "completion.json", dict(
        complete=not errors, expected_datasets=len(design)*args.datasets,
        completed_datasets=len(rows), failed_datasets=len(errors),
        seconds=time.perf_counter()-start,
        max_decomposition_error=float(np.max(np.abs(raw.G-raw.delta-raw.epsilon))) if len(raw) else None,
        outputs_sha256={p.name: sha256_file(p) for p in sorted(args.output_dir.glob("*.csv"))}))
    if errors:
        raise SystemExit(f"Incomplete run: {len(errors)} failed datasets retained")
    print(f"Complete: {len(rows)} dataset-level records; {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
