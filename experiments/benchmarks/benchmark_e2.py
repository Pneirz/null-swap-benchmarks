"""E2: conditional rank test with an ESTIMATED conditional law.

E2 evaluates estimated conditional replacement laws.

Changes relative to the frozen generator in benchmark.py:
  * A depends on the covariates: P(A=1 | W) = expit(GAMMA * u(W)), u(W) = mean of the
    standardized first two Wisconsin columns. Z = A XOR E, E ~ Bernoulli(q).
  * The replacement law is either exact (oracle), or estimated from a separate
    unlabeled sample of X (kind 'well', 'misspec', 'boost'), or from the analysis
    rows themselves (source 'same', outside the theory of Berrett et al. 2020).
  * Truths are computed exactly by enumeration over the 569 Wisconsin rows.

The learner is the pairwise penalized logistic used in the 400-dataset comparison
(l1, C=0.1, liblinear with random_state=0), so E2 changes only the law.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import benchmark as base  # noqa: E402  frozen mean_z and holm only

REAL = load_breast_cancer().data.astype(float)
W_MEAN = REAL.mean(0)
W_SD = REAL.std(0)
MEDIAN0 = float(np.median(REAL[:, 0]))
GAMMA = 0.8  # Checked on the development seed only
UNLABELED_N = 5000

# (scenario, n, q): q is the rate at which Z differs from A. q = 0.5 makes Z independent of A.
CONFIGS = (
    ("global_null", 512, 0.2),
    ("xor_noisy", 512, 0.2),
    ("xor_noisy", 1024, 0.2),
    ("xor_independent", 512, 0.5),
)
# Same four entries as the frozen generator: target, context (B, Z; W is always in context).
ENTRIES = ((0, (1,)), (2, (0, 1)), (0, (1, 2)), (3, (0, 1, 2)))
METHODS = ("conditional_sampler_rank", "marginal_perm_rank", "loco_holdout_z", "cpi_sampler_holdout_z")
C_PAIR = "l1:0.1"
SOLVER_SEED = 0
EVALUATION_SEED = None  # set by --seed
DEVELOPMENT_SEED = 17


def u_of(x):
    """Fixed covariate score u(W) from raw Wisconsin columns 0 and 1 (columns 4 and 5 of x)."""
    return ((x[:, 4] - W_MEAN[0]) / W_SD[0] + (x[:, 5] - W_MEAN[1]) / W_SD[1]) / 2


U_ALL = u_of(np.column_stack((np.zeros((len(REAL), 4)), REAL)))  # score of each real row


def generate(rng, scenario, n, q, with_y=True):
    idx = rng.integers(0, len(REAL), n)
    w = REAL[idx]
    pa = expit(GAMMA * U_ALL[idx])
    a = (rng.random(n) < pa).astype(int)
    b = rng.integers(0, 2, n)
    noise = rng.integers(0, 2, n)
    e = rng.binomial(1, q, n)
    z = a ^ e
    x = np.column_stack((a, b, z, noise, w))
    if not with_y:
        return x, None
    mu = 0.5 + 0.1 * (2 * (w[:, 0] > MEDIAN0) - 1)
    if scenario != "global_null":
        mu = mu + 0.2 * (2 * (a ^ b) - 1)
    y = rng.binomial(1, mu)
    return x, y


def truth(scenario, q):
    """Exact Bayes gains of the four entries, by enumeration over the 569 real rows.

    Under the xor scenarios the mean of Y differs by 0.4 between A=0 and A=1 for both
    values of B, so the squared gap is 0.16 and each entry's gain is 0.16 times the
    variance of A given its context.
    """
    if scenario == "global_null":
        return (0.0, 0.0, 0.0, 0.0)
    pa = expit(GAMMA * U_ALL)
    j0 = 0.16 * np.mean(pa * (1 - pa))
    total = 0.0
    for z in (0, 1):
        l1 = (1 - q) if z == 1 else q
        l0 = q if z == 1 else (1 - q)
        pz = pa * l1 + (1 - pa) * l0
        post = pa * l1 / pz
        total = total + pz * post * (1 - post)
    j2 = 0.16 * np.mean(total)
    return (float(j0), 0.0, float(j2), 0.0)


def oracle_prob(x, q, target, context):
    if target == 3:
        return np.full(len(x), 0.5)
    if target == 2:
        return np.where(x[:, 0] == 1, 1 - q, q).astype(float)
    pa = expit(GAMMA * u_of(x))
    if 2 in context:
        l1 = np.where(x[:, 2] == 1, 1 - q, q)
        l0 = np.where(x[:, 2] == 1, q, 1 - q)
        return pa * l1 / (pa * l1 + (1 - pa) * l0)
    return pa


def design(x, context, kind):
    bits = x[:, list(context)].astype(float)
    if kind == "boost":
        return np.column_stack((bits, x[:, 4:34]))
    w0 = (x[:, 4] - W_MEAN[0]) / W_SD[0]
    if kind == "misspec":
        return np.column_stack((bits, w0))
    w1 = (x[:, 5] - W_MEAN[1]) / W_SD[1]
    return np.column_stack((bits, w0, w1))


def fit_sampler(x_source, target, context, kind):
    y = x_source[:, target].astype(int)
    if y.min() == y.max():
        constant = float(y[0])
        return lambda xx: np.full(len(xx), constant)
    feats = design(x_source, context, kind)
    if kind == "boost":
        model = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    else:
        model = LogisticRegression(C=1e6, max_iter=2000)
    model.fit(feats, y)
    return lambda xx: model.predict_proba(design(xx, context, kind))[:, 1]


def fit(x_train, y_train, penalty_c=C_PAIR):
    """Pairwise penalized logistic, as used in the 400-dataset comparison."""
    if y_train.min() == y_train.max():
        constant = float(y_train[0])
        return (lambda x: np.full(len(x), constant)), True
    kind, strength = penalty_c.split(":")
    scaler = StandardScaler().fit(x_train)
    expand = PolynomialFeatures(degree=2, include_bias=False)
    model = LogisticRegression(C=float(strength), l1_ratio=1.0, solver="liblinear", max_iter=2000, tol=1e-6,
                               random_state=SOLVER_SEED)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(expand.fit_transform(scaler.transform(x_train)), y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return (lambda x: model.predict_proba(expand.transform(scaler.transform(x)))[:, 1]), converged


def evaluate(task):
    config_index, dataset, seed_root, kind, source, k = task
    scenario, n, q = CONFIGS[config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    x, y = generate(rng, scenario, n, q)
    x_unlabeled, _ = generate(rng, scenario, UNLABELED_N, q, with_y=False)
    order = rng.permutation(n)
    train, test = order[: n // 2], order[n // 2:]
    known = truth(scenario, q)
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    details = []
    nonconverged = 0
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        reduced = columns[:-1]
        tpos = len(columns) - 1
        orig = x[:, columns].copy()
        predict_orig, ok = fit(orig[train], y[train])
        nonconverged += not ok
        loss_original = (y[test] - predict_orig(orig[test])) ** 2
        original_risk = float(loss_original.mean())

        predict_reduced, ok = fit(x[train][:, reduced], y[train])
        nonconverged += not ok
        loco_diff = (y[test] - predict_reduced(x[test][:, reduced])) ** 2 - loss_original
        pvalues[2, entry] = base.mean_z(loco_diff)

        if kind == "oracle":
            prob = oracle_prob(x, q, target, context)
        else:
            source_x = x_unlabeled if source == "separate" else x
            prob = fit_sampler(source_x, target, context, kind)(x)

        cand = orig.copy()
        lower = 0
        for _ in range(k):
            cand[:, tpos] = rng.binomial(1, prob)
            pred, ok = fit(cand[train], y[train])
            nonconverged += not ok
            risk = np.mean((y[test] - pred(cand[test])) ** 2)
            lower += risk <= original_risk + 1e-14
        pvalues[0, entry] = (1 + lower) / (k + 1)

        lower = 0
        for _ in range(k):
            cand[:, tpos] = rng.permutation(orig[:, tpos])
            pred, ok = fit(cand[train], y[train])
            nonconverged += not ok
            risk = np.mean((y[test] - pred(cand[test])) ** 2)
            lower += risk <= original_risk + 1e-14
        pvalues[1, entry] = (1 + lower) / (k + 1)

        diffs = []
        for _ in range(20):
            ct = orig[test].copy()
            ct[:, tpos] = rng.binomial(1, prob[test])
            diffs.append((y[test] - predict_orig(ct)) ** 2 - loss_original)
        pvalues[3, entry] = base.mean_z(np.mean(diffs, axis=0))
        details.append((original_risk, float(np.mean(loco_diff))))

    records = []
    for method, label in enumerate(METHODS):
        decisions = base.holm(pvalues[method])
        for entry, (target, context) in enumerate(ENTRIES):
            records.append(dict(config=config_index, scenario=scenario, n=n, q=q, sampler=kind, source=source,
                dataset=dataset, method=label, entry=entry, target=target,
                context=",".join(map(str, context)) + ";W30", J=known[entry], is_null=known[entry] == 0,
                p_value=pvalues[method, entry], holm_reject=int(decisions[entry]),
                original_brier=details[entry][0], loco_mean=details[entry][1], nonconverged_fits=nonconverged))
    return records


def law_check(task):
    """Development diagnostic: distance between the estimated and exact conditional probabilities."""
    kind, source, seed = task
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99, 0]))
    scenario, n, q = CONFIGS[1]
    x, _ = generate(rng, scenario, n, q)
    x_unlabeled, _ = generate(rng, scenario, UNLABELED_N, q, with_y=False)
    out = []
    for entry, (target, context) in enumerate(ENTRIES):
        exact = oracle_prob(x, q, target, context)
        source_x = x_unlabeled if source == "separate" else x
        est = fit_sampler(source_x, target, context, kind)(x)
        out.append(dict(kind=kind, source=source, entry=entry, mean_abs_error=float(np.mean(np.abs(est - exact)))))
    return out


def summary(output: Path):
    data = pd.read_csv(output / "decisions.csv")
    rows = []
    for (config, method), sub in data.groupby(["config", "method"]):
        per = sub.drop_duplicates(["dataset", "entry"])
        null = per[per.is_null]
        datasets = sub.dataset.nunique()
        any_null = null.groupby("dataset").holm_reject.max()
        error = float(any_null.mean()) if len(any_null) else float("nan")
        rejects = per.groupby("entry").holm_reject.mean()
        rows.append(dict(config=config, method=method, datasets=datasets, familywise_error=error,
            **{f"reject_entry{e}": float(rejects.get(e, np.nan)) for e in range(len(ENTRIES))}))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "summary.csv", index=False)
    print(frame.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=400)
    parser.add_argument("--replacements", type=int, default=79)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--kind", choices=("well", "misspec", "boost", "oracle"), default="well")
    parser.add_argument("--source", choices=("separate", "same"), default="separate")
    parser.add_argument("--configs", type=str, default="0,1,2,3")
    parser.add_argument("--law-check", action="store_true")
    args = parser.parse_args()
    global EVALUATION_SEED
    EVALUATION_SEED = args.seed

    if args.law_check:
        tasks = [(kind, source, args.seed) for kind in ("well", "misspec", "boost") for source in ("separate", "same")]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for result in pool.map(law_check, tasks) for r in result]
        args.output.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(rows).to_csv(args.output / "law_check.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "datasets").mkdir()
    configs = [int(c) for c in args.configs.split(",")]
    manifest = dict(seed=args.seed, replicates=args.replicates, K=args.replacements, gamma=GAMMA,
        unlabeled_n=UNLABELED_N, configs=CONFIGS, entries=ENTRIES, methods=METHODS, learner=f"pairwise {C_PAIR}",
        sampler=args.kind, source=args.source, python_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_generator_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        truths={str(c): truth(CONFIGS[c][0], CONFIGS[c][2]) for c in configs})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    tasks = [(c, d, args.seed, args.kind, args.source, args.replacements)
             for c in configs for d in range(args.replicates)]
    started = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(evaluate, tasks)):
            pd.DataFrame(rows).to_csv(args.output / "datasets" / f"{index:05d}.csv", index=False)
            records.extend(rows)
            if index % 50 == 0:
                print(f"Saved {index + 1}/{len(tasks)} datasets, seconds {time.perf_counter() - started:.0f}", flush=True)
    pd.DataFrame(records).to_csv(args.output / "decisions.csv", index=False)
    summary(args.output)


if __name__ == "__main__":
    main()
