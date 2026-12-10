"""Route A rerun with a learner that can represent pairwise interactions.

The data generator, the four-query family, the truths, Holm and the summary
come unchanged from benchmark.py. Only the learner changes:
penalized logistic regression on standardized inputs plus all degree-2
products, with the penalty type and strength chosen on development seeds.
Coleman's tree-shuffling procedure needs forests and is omitted.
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
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import benchmark as base  # noqa: E402  frozen generator, truths, Holm, summary

METHODS = ("conditional_relearn_rank", "loco_holdout_z", "cpi_oracle_holdout_z")
ENTRIES = base.ENTRIES
CONFIGS = base.CONFIGS
C_GRID = tuple(f'l2:{c}' for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)) + \
    tuple(f'l1:{c}' for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0))
DEVELOPMENT_SEED = 17
# Common solver seed for every fit (see DESVIACION.md). It does not draw from
# the data generator, so datasets and candidate columns match the first run.
SOLVER_SEED = 0


def fit(x_train, y_train, penalty_c, solver_seed=SOLVER_SEED):
    """Standardize on training rows, expand to degree 2 and fit.

    Returns a function giving the probability of class one, and a convergence
    flag. A constant training response yields that constant as prediction.
    """
    if y_train.min() == y_train.max():
        constant = float(y_train[0])
        return (lambda x: np.full(len(x), constant)), True
    kind, strength = penalty_c.split(':')
    scaler = StandardScaler().fit(x_train)
    expand = PolynomialFeatures(degree=2, include_bias=False)
    if kind == 'l1':
        model = LogisticRegression(C=float(strength), l1_ratio=1.0, solver='liblinear', max_iter=2000, tol=1e-6,
                                   random_state=solver_seed)
    else:
        model = LogisticRegression(C=float(strength), max_iter=2000, tol=1e-6, random_state=solver_seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(expand.fit_transform(scaler.transform(x_train)), y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return (lambda x: model.predict_proba(expand.transform(scaler.transform(x)))[:, 1]), converged


def fit_predict(x_train, y_train, x_test, penalty_c, solver_seed=SOLVER_SEED):
    predict, converged = fit(x_train, y_train, penalty_c, solver_seed)
    return predict(x_test), converged


def xor_contrast(predict, x_test):
    """Learned XOR contrast C(f) of the entry-0 full fit, averaged over test W.

    Entry-0 columns are (B, W..., A); A and B are set to each of their four values.
    """
    def at(a_value, b_value):
        grid = x_test.copy()
        grid[:, 0] = b_value
        grid[:, -1] = a_value
        return predict(grid)
    return float(np.mean((at(0, 1) + at(1, 0) - at(0, 0) - at(1, 1)) / 2))


def evaluate(task):
    config_index, dataset, seed_root, penalty_c, k, solver_seed = task
    scenario, n = CONFIGS[config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    x, y = base.generate(rng, scenario, n)
    order = rng.permutation(n)
    train, test = order[:n // 2], order[n // 2:]
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    details = []
    nonconverged = 0
    known_gains = base.truth(scenario)
    started = time.perf_counter()
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        reduced_columns = columns[:-1]
        original_x = x[:, columns].copy()
        target_position = len(columns) - 1
        predict_original, ok = fit(original_x[train], y[train], penalty_c, solver_seed)
        nonconverged += not ok
        prediction = predict_original(original_x[test])
        if entry == 0:
            contrast = xor_contrast(predict_original, original_x[test])
        loss_original = (y[test] - prediction) ** 2
        original_risk = float(loss_original.mean())
        reduced_prediction, ok = fit_predict(x[train][:, reduced_columns], y[train], x[test][:, reduced_columns], penalty_c, solver_seed)
        nonconverged += not ok
        loco_difference = (y[test] - reduced_prediction) ** 2 - loss_original
        pvalues[1, entry] = base.mean_z(loco_difference)

        conditional = base.conditional_probability(x, scenario, target, context)
        candidate_x = original_x.copy()
        lower_risks = 0
        for _ in range(k):
            candidate_x[:, target_position] = rng.binomial(1, conditional)
            candidate_prediction, ok = fit_predict(candidate_x[train], y[train], candidate_x[test], penalty_c, solver_seed)
            nonconverged += not ok
            lower_risks += np.mean((y[test] - candidate_prediction) ** 2) <= original_risk + 1e-14
        pvalues[0, entry] = (1 + lower_risks) / (k + 1)

        differences = []
        for _ in range(20):
            candidate_test = original_x[test].copy()
            candidate_test[:, target_position] = rng.binomial(1, conditional[test])
            differences.append((y[test] - predict_original(candidate_test)) ** 2 - loss_original)
        pvalues[2, entry] = base.mean_z(np.mean(differences, axis=0))
        details.append((original_risk, float(np.mean(loco_difference))))
    elapsed = time.perf_counter() - started
    records = []
    for method, label in enumerate(METHODS):
        decisions = base.holm(pvalues[method])
        for entry, (target, context) in enumerate(ENTRIES):
            records.append(dict(scenario=scenario, n=n, dataset=dataset, method=label, entry=entry, target=target,
                context=','.join(map(str, context)) + ';W30', p_features=len(context) + 31, J=known_gains[entry],
                is_null=known_gains[entry] == 0, p_value=pvalues[method, entry], holm_reject=int(decisions[entry]),
                original_brier=details[entry][0], loco_mean=details[entry][1], seconds=elapsed,
                learned_xor_contrast=contrast, nonconverged_fits=nonconverged))
    return records


def development_brier(task):
    """Test Brier of the entry-0 full fit for each penalty, on development seeds only."""
    dataset, n = task
    rng = np.random.default_rng(np.random.SeedSequence([DEVELOPMENT_SEED, 1, dataset]))
    x, y = base.generate(rng, "noisy_copy", n)
    order = rng.permutation(n)
    train, test = order[:n // 2], order[n // 2:]
    columns = [1, *range(4, 34), 0]
    return [float(np.mean((y[test] - fit_predict(x[train][:, columns], y[train], x[test][:, columns], c)[0]) ** 2))
            for c in C_GRID]


def main(*, default_seed=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replicates', type=int, default=400)
    parser.add_argument('--replacements', type=int, default=79)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--penalty', type=str, help="'l1:C' or 'l2:C'")
    parser.add_argument('--unseeded-solver', action='store_true',
                        help='reproduce the run with uncontrolled solver randomness')
    parser.add_argument('--develop', type=Path, help='write penalty selection and timing to this directory')
    parser.add_argument('--seed', type=int, default=default_seed, required=default_seed is None, help='evaluation root seed (new for E1)')
    args = parser.parse_args()
    if args.develop:
        args.develop.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            scores = np.array(list(pool.map(development_brier, [(d, 512) for d in range(40)])))
        table = pd.DataFrame(scores, columns=list(C_GRID))
        table.to_csv(args.develop / 'penalty_brier.csv', index=False)
        chosen = C_GRID[int(np.argmin(scores.mean(axis=0)))]
        started = time.perf_counter()
        evaluate((1, 0, DEVELOPMENT_SEED, chosen, args.replacements, SOLVER_SEED))
        timing = time.perf_counter() - started
        result = dict(rule='minimize mean test Brier of the entry-0 full fit over the joint L2/L1 grid, noisy_copy N=512, 40 development datasets',
                      grid=C_GRID, mean_brier=dict(zip(C_GRID, scores.mean(axis=0).tolist())),
                      constant_half_brier=0.25,
                      chosen_C=chosen, seconds_one_dataset_N512=timing, development_seed=DEVELOPMENT_SEED)
        (args.develop / 'development.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        return
    if args.output is None or args.penalty is None:
        parser.error('--output and --penalty are required for evaluation')
    solver_seed = None if args.unseeded_solver else SOLVER_SEED
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'datasets').mkdir()
    manifest = dict(replicates=args.replicates, learner='penalized logistic, standardized inputs, all degree-2 terms',
        C=args.penalty, K=args.replacements, seed=args.seed, solver_seed=solver_seed, configurations=CONFIGS, family=ENTRIES,
        methods=METHODS, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_generator_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest())
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    tasks = [(i, d, args.seed, args.penalty, args.replacements, solver_seed)
             for i in range(len(CONFIGS)) for d in range(args.replicates)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(evaluate, tasks)):
            pd.DataFrame(rows).to_csv(args.output / 'datasets' / f'{index:05d}.csv', index=False)
            if index % 20 == 0:
                print(f'Saved {index + 1}/{len(tasks)} datasets, seconds {time.perf_counter() - started:.0f}', flush=True)
    base.summary(args.output)
    data = pd.read_csv(args.output / 'decisions.csv').drop_duplicates(['scenario', 'n', 'dataset'])
    extra = data.groupby(['scenario', 'n']).agg(learned_xor_contrast=('learned_xor_contrast', 'mean'),
        nonconverged_fits=('nonconverged_fits', 'sum')).reset_index()
    extra.to_csv(args.output / 'learner_diagnostics.csv', index=False)
    print(extra.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
