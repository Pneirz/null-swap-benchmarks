"""E3: learner chosen inside the procedure, on a selection split.

Route A, step E3 (PLAN_RUTA_A_20261123.md, reduced design approved 23/11/2026).

Per dataset and entry:
  1. A selection split (25 % of rows) chooses one of three learners by 5-fold CV Brier.
  2. The remaining 75 % is split in halves, train and test.
  3. The conditional rank test (K = 79 exact replacements), LOCO-free: the chosen learner
     is refit on train for each candidate, and CPI with the chosen learner is reported too.

Two interaction forms share the same null: XOR of A and B (as in E2) and a threshold
interaction A * 1[W1 > median], with amplitude calibrated so that the Bayes gain of A given
B, W equals the XOR value at GAMMA (see truth()).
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

import benchmark as base  # noqa: E402  mean_z, holm
import benchmark_e2 as e2  # noqa: E402  REAL, U_ALL, GAMMA, oracle_prob, MEDIAN0, pairwise fit

ENTRIES = e2.ENTRIES
LEARNERS = ("pairs_l1", "forest100", "boost")
METHODS = ("conditional_selected_rank", "cpi_selected_holdout_z")
TREES = 300
CV_FOLDS = 5
# Threshold amplitude: chosen so that E[(effect)^2 p(1-p) T] reproduces the XOR Bayes gain of entry 0.
# Calibrated in truth(); the constant below is the value printed by calibrate().
AMP_THRESHOLD = 0.28536
CONFIGS = (
    ("global_null", 512, 0.2, "none"),
    ("interaction", 512, 0.2, "xor"),
    ("interaction", 512, 0.2, "threshold"),
)
T_ROWS = (e2.REAL[:, 0] > e2.MEDIAN0).astype(float)


def generate(rng, scenario, n, q, form, with_y=True):
    idx = rng.integers(0, len(e2.REAL), n)
    w = e2.REAL[idx]
    pa = expit(e2.GAMMA * e2.U_ALL[idx])
    a = (rng.random(n) < pa).astype(int)
    b = rng.integers(0, 2, n)
    noise = rng.integers(0, 2, n)
    z = a ^ rng.binomial(1, q, n)
    x = np.column_stack((a, b, z, noise, w))
    if not with_y:
        return x, None
    mu = 0.5 + 0.1 * (2 * (w[:, 0] > e2.MEDIAN0) - 1)
    if scenario != "global_null":
        if form == "xor":
            mu = mu + 0.2 * (2 * (a ^ b) - 1)
        else:
            mu = mu + AMP_THRESHOLD * (2 * (a * (w[:, 0] > e2.MEDIAN0)) - 1)
    y = rng.binomial(1, mu)
    return x, y


def truth(scenario, q, form):
    """Exact Bayes gains of the four entries. Threshold form: A's effect is 2*AMP on rows with T = 1."""
    if scenario == "global_null":
        return (0.0, 0.0, 0.0, 0.0)
    pa = expit(e2.GAMMA * e2.U_ALL)
    if form == "xor":
        return e2.truth(scenario, q)
    step = (2 * AMP_THRESHOLD) ** 2
    j0 = step * np.mean(pa * (1 - pa) * T_ROWS)
    total = 0.0
    for z in (0, 1):
        l1 = (1 - q) if z == 1 else q
        l0 = q if z == 1 else (1 - q)
        pz = pa * l1 + (1 - pa) * l0
        post = pa * l1 / pz
        total = total + pz * post * (1 - post) * T_ROWS
    j2 = step * np.mean(total)
    return (float(j0), 0.0, float(j2), 0.0)


def calibrate():
    """Amplitude that matches the XOR Bayes gain of entry 0: 4 a^2 E[p(1-p)T] = 0.16 E[p(1-p)]."""
    pa = expit(e2.GAMMA * e2.U_ALL)
    xor_gain = 0.16 * np.mean(pa * (1 - pa))
    return float(np.sqrt(xor_gain / (4 * np.mean(pa * (1 - pa) * T_ROWS))))


def make_predictor(name, x_train, y_train, seed):
    """Fit one learner on the training rows and return a function giving probabilities."""
    if y_train.min() == y_train.max():
        constant = float(y_train[0])
        return (lambda x: np.full(len(x), constant)), True
    if name == "pairs_l1":
        return e2.fit(x_train, y_train)
    if name == "forest100":
        model = RandomForestRegressor(n_estimators=TREES, max_features="sqrt", min_samples_leaf=5, bootstrap=True,
            random_state=seed, n_jobs=1).fit(x_train, y_train)
        return (lambda x: model.predict(x)), True
    if name == "boost":
        model = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(x_train, y_train)
        return (lambda x: model.predict_proba(x)[:, 1]), True
    raise ValueError(name)


def select(x_sel, y_sel, rng_seed, rng):
    """Return the learner with the lowest 5-fold CV Brier on the selection rows, and the scores."""
    scores = {}
    folds = np.arange(len(y_sel)) % CV_FOLDS
    rng.shuffle(folds)
    for name in LEARNERS:
        errors = []
        for fold in range(CV_FOLDS):
            tr, te = folds != fold, folds == fold
            predict, _ = make_predictor(name, x_sel[tr], y_sel[tr], rng_seed)
            errors.append(np.mean((y_sel[te] - predict(x_sel[te])) ** 2))
        scores[name] = float(np.mean(errors))
    chosen = min(scores, key=scores.get)
    return chosen, scores


def evaluate(task):
    config_index, dataset, seed_root, k = task
    scenario, n, q, form = CONFIGS[config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    x, y = generate(rng, scenario, n, q, form)
    order = rng.permutation(n)
    sel = order[: n // 4]
    rest = order[n // 4:]
    train, test = rest[: len(rest) // 2], rest[len(rest) // 2:]
    known = truth(scenario, q, form)
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    records = []
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        tpos = len(columns) - 1
        orig = x[:, columns].copy()
        chosen, scores = select(orig[sel], y[sel], dataset + 1000 * entry + seed_root, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        predict_orig, _ = make_predictor(chosen, orig[train], y[train], seed)
        loss_orig = (y[test] - predict_orig(orig[test])) ** 2
        risk = float(loss_orig.mean())
        prob = e2.oracle_prob(x, q, target, context)
        cand = orig.copy()
        lower = 0
        for _ in range(k):
            cand[:, tpos] = rng.binomial(1, prob)
            pc, _ = make_predictor(chosen, cand[train], y[train], seed)
            lower += np.mean((y[test] - pc(cand[test])) ** 2) <= risk + 1e-14
        pvalues[0, entry] = (1 + lower) / (k + 1)
        diffs = []
        for _ in range(20):
            ct = orig[test].copy()
            ct[:, tpos] = rng.binomial(1, prob[test])
            diffs.append((y[test] - predict_orig(ct)) ** 2 - loss_orig)
        pvalues[1, entry] = base.mean_z(np.mean(diffs, axis=0))
        records.append(dict(entry=entry, chosen=chosen, **{f"cv_brier_{name}": scores[name] for name in LEARNERS}))
    out = []
    for method, label in enumerate(METHODS):
        decisions = base.holm(pvalues[method])
        for entry, (target, context) in enumerate(ENTRIES):
            out.append(dict(config=config_index, scenario=scenario, n=n, q=q, form=form, dataset=dataset,
                method=label, entry=entry, target=target, J=known[entry], is_null=known[entry] == 0,
                p_value=pvalues[method, entry], holm_reject=int(decisions[entry]),
                chosen=records[entry]["chosen"], **{k2: v for k2, v in records[entry].items() if k2.startswith("cv_")}))
    return out


def summary(output: Path):
    data = pd.read_csv(output / "decisions.csv")
    rows = []
    for (config, method), sub in data.groupby(["config", "method"]):
        per = sub.drop_duplicates(["dataset", "entry"])
        null_any = per[per.is_null].groupby("dataset").holm_reject.max()
        counts = per.drop_duplicates(["dataset", "entry"]).groupby("entry").holm_reject.mean()
        choice = per[per.entry == 0].chosen.value_counts(normalize=True).round(3).to_dict()
        rows.append(dict(config=config, method=method, datasets=per.dataset.nunique(),
            familywise_error_nulls=float(null_any.mean()) if len(null_any) else np.nan,
            **{f"reject_entry{e}": float(counts.get(e, np.nan)) for e in range(len(ENTRIES))},
            choice_entry0=json.dumps(choice)))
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
    parser.add_argument("--configs", type=str, default="0,1,2")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.calibrate:
        print(f"AMP_THRESHOLD calibrated = {calibrate():.6f}; truth threshold = {truth('interaction', 0.2, 'threshold')}")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "datasets").mkdir()
    configs = [int(c) for c in args.configs.split(",")]
    manifest = dict(seed=args.seed, replicates=args.replicates, K=args.replacements, gamma=e2.GAMMA,
        learners=LEARNERS, forest_trees=TREES, cv_folds=CV_FOLDS, selection_share=0.25, methods=METHODS,
        configs=CONFIGS, entries=ENTRIES, amp_threshold=AMP_THRESHOLD,
        truths={str(c): truth(CONFIGS[c][0], CONFIGS[c][2], CONFIGS[c][3]) for c in configs},
        e3_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        e2_sha256=hashlib.sha256(Path(e2.__file__).read_bytes()).hexdigest())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    global_seed = args.seed
    tasks = [(c, d, global_seed, args.replacements) for c in configs for d in range(args.replicates)]
    started = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(evaluate, tasks)):
            records.extend(rows)
            if index % 50 == 0:
                print(f"Saved {index + 1}/{len(tasks)} datasets, seconds {time.perf_counter() - started:.0f}", flush=True)
    pd.DataFrame(records).to_csv(args.output / "decisions.csv", index=False)
    summary(args.output)


if __name__ == "__main__":
    main()
