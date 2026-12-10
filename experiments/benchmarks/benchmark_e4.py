"""E4: exact rank test versus CPI with few test rows, log loss, known conditional law.

Route A, step E4 (see PLAN_RUTA_A_20261123.md). Uses the E2 generator in the global null,
so every entry has zero Bayes gain. The conditional law is exact in both methods, which
isolates the finite-sample behaviour of the rank test (exact level) from the normal
approximation of CPI.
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import benchmark as base  # noqa: E402  mean_z, holm
import benchmark_e2 as e2  # noqa: E402  generator, exact laws

ENTRIES = e2.ENTRIES
METHODS = ("rank_exact", "cpi_oracle_holdout_z")
TOTAL_ROWS = (64, 128)  # test rows are half of these: 32 and 64
C_LEARNER = 1.0


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(x_train, y_train):
    if y_train.min() == y_train.max():
        constant = float(y_train[0])
        return lambda x: np.full(len(x), constant), True
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=C_LEARNER, max_iter=2000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(scaler.transform(x_train), y_train)
    ok = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return (lambda x: model.predict_proba(scaler.transform(x))[:, 1]), ok


def evaluate(task):
    config_index, dataset, seed_root, k = task
    n = TOTAL_ROWS[config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    x, y = e2.generate(rng, "global_null", n, 0.2)
    order = rng.permutation(n)
    train, test = order[: n // 2], order[n // 2:]
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        tpos = len(columns) - 1
        orig = x[:, columns].copy()
        prob = e2.oracle_prob(x, 0.2, target, context)
        predict, _ = fit(orig[train], y[train])
        loss_orig = log_loss(y[test], predict(orig[test]))
        risk = float(loss_orig.mean())
        lower = 0
        cand = orig.copy()
        for _ in range(k):
            cand[:, tpos] = rng.binomial(1, prob)
            pc, _ = fit(cand[train], y[train])
            lower += np.mean(log_loss(y[test], pc(cand[test]))) <= risk + 1e-14
        pvalues[0, entry] = (1 + lower) / (k + 1)
        diffs = []
        for _ in range(20):
            ct = orig[test].copy()
            ct[:, tpos] = rng.binomial(1, prob[test])
            diffs.append(log_loss(y[test], predict(ct)) - loss_orig)
        pvalues[1, entry] = base.mean_z(np.mean(diffs, axis=0))
    records = []
    for method, label in enumerate(METHODS):
        decisions = base.holm(pvalues[method])
        for entry in range(len(ENTRIES)):
            records.append(dict(n=n, test_rows=n // 2, dataset=dataset, method=label, entry=entry,
                p_value=pvalues[method, entry], holm_reject=int(decisions[entry])))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--replacements", type=int, default=79)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(seed=args.seed, replicates=args.replicates, K=args.replacements, total_rows=TOTAL_ROWS,
        learner=f"logistic L2 C={C_LEARNER}, standardized, bits + 30 covariates", methods=METHODS,
        e4_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        e2_sha256=hashlib.sha256(Path(e2.__file__).read_bytes()).hexdigest())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tasks = [(c, d, args.seed, args.replacements) for c in range(len(TOTAL_ROWS)) for d in range(args.replicates)]
    started = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(evaluate, tasks)):
            records.extend(rows)
            if index % 200 == 0:
                print(f"Saved {index + 1}/{len(tasks)} datasets, seconds {time.perf_counter() - started:.0f}", flush=True)
    data = pd.DataFrame(records)
    data.to_csv(args.output / "decisions.csv", index=False)
    summary = data.assign(any_reject=data.holm_reject).groupby(["n", "test_rows", "method", "dataset"]).any_reject.max()
    rows = []
    for (n, test_rows, method), sub in summary.groupby(level=[0, 1, 2]):
        error = float(sub.astype(float).mean())
        count = int(sub.astype(int).sum())
        rows.append(dict(n=n, test_rows=test_rows, method=method, datasets=len(sub), error_count=count,
            familywise_error=error))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "summary.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
