"""Semisynthetic holdout benchmark with oracle conditional laws and forests."""
from __future__ import annotations

import argparse
import csv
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
from scipy.stats import beta, norm
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestRegressor


HERE = Path(__file__).resolve().parent
METHODS = ("conditional_relearn_rank", "loco_holdout_z", "cpi_oracle_holdout_z", "coleman_marginal_tree_permutation")
ENTRIES = ((0, (1,)), (2, (0, 1)), (0, (1, 2)), (3, (0, 1, 2)))
CONFIGS = (("global_null", 512), ("noisy_copy", 512), ("exact_input_copy", 512), ("exact_response_copy", 512), ("noisy_copy", 1024))


def source_data():
    data = load_breast_cancer()
    return np.asarray(data.data, dtype=np.float64)


def generate(rng, scenario, n):
    real = source_data()
    sampled = real[rng.integers(0, len(real), n)]
    a, b, noise = rng.integers(0, 2, (3, n))
    q = 0.0 if scenario == "exact_input_copy" else 0.2
    z = a ^ rng.binomial(1, q, n)
    xor = a ^ b
    h = 2 * (sampled[:, 0] > np.median(real[:, 0])) - 1
    probability = 0.5 + 0.1*h
    if scenario != "global_null":
        probability = probability + 0.2*(2*xor-1)
    if scenario == "exact_response_copy":
        probability = xor.astype(float)
    y = rng.binomial(1, probability)
    if scenario == "exact_response_copy":
        z = y.copy()
    x = np.column_stack((a, b, z, noise, sampled))
    return x, y


def conditional_probability(x, scenario, target, context):
    if target == 3 or (target == 0 and 2 not in context):
        return np.full(len(x), 0.5)
    if target == 2:
        if scenario == "exact_response_copy":
            return (x[:, 0].astype(int) ^ x[:, 1].astype(int)).astype(float)
        q = 0.0 if scenario == "exact_input_copy" else 0.2
        return np.where(x[:, 0] == 1, 1-q, q)
    if target == 0 and 2 in context:
        if scenario == "exact_response_copy":
            return (x[:, 1].astype(int) ^ x[:, 2].astype(int)).astype(float)
        q = 0.0 if scenario == "exact_input_copy" else 0.2
        return np.where(x[:, 2] == 1, 1-q, q)
    raise ValueError((target, context))


def truth(scenario):
    if scenario == "global_null":
        return (0.0, 0.0, 0.0, 0.0)
    if scenario == "exact_response_copy":
        return (0.25, 0.0, 0.0, 0.0)
    return (0.04, 0.0, 0.0 if scenario == "exact_input_copy" else 0.0256, 0.0)


def forest(seed, n_train, trees):
    return RandomForestRegressor(n_estimators=trees, max_features="sqrt", min_samples_leaf=5,
        bootstrap=True, max_samples=max(10, int(n_train**0.6)), random_state=seed, n_jobs=1)


def fit_predict(x_train, y_train, x_test, seed, trees):
    fitted = forest(seed, len(y_train), trees).fit(x_train, y_train)
    prediction = fitted.predict(x_test)
    return fitted, prediction


def mean_z(differences):
    mean = float(np.mean(differences))
    se = float(np.std(differences, ddof=1)/np.sqrt(len(differences)))
    if se < 1e-14:
        return 1.0 if mean <= 1e-14 else 0.0
    return float(norm.sf(mean/se))


def holm(values):
    rejected = np.zeros(len(values), dtype=bool)
    for position, index in enumerate(np.argsort(values)):
        if values[index] > .05/(len(values)-position):
            break
        rejected[index] = True
    return rejected


def coleman_p(original_trees, replaced_trees, y, rng, draws):
    predictions = np.vstack((original_trees, replaced_trees))
    b = len(original_trees)
    total = predictions.sum(axis=0)
    observed = np.mean((y-replaced_trees.mean(axis=0))**2)-np.mean((y-original_trees.mean(axis=0))**2)
    exceed = 0
    for _ in range(draws):
        selected = rng.choice(2*b, b, replace=False)
        first = predictions[selected].sum(axis=0)
        difference = np.mean((y-(total-first)/b)**2)-np.mean((y-first/b)**2)
        exceed += difference >= observed-1e-14
    return (1+exceed)/(draws+1)


def evaluate(task):
    config_index, dataset, seed_root, trees, k = task
    scenario, n = CONFIGS[config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    x, y = generate(rng, scenario, n)
    order = rng.permutation(n)
    train, test = order[:n//2], order[n//2:]
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    details = []
    known_gains = truth(scenario)
    started = time.perf_counter()
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        reduced_columns = columns[:-1]
        original_x = x[:, columns].copy()
        target_position = len(columns)-1
        fit_seed = int(rng.integers(0, 2**31-1))
        original, prediction = fit_predict(original_x[train], y[train], original_x[test], fit_seed, trees)
        loss_original = (y[test]-prediction)**2
        original_risk = float(loss_original.mean())
        _, reduced_prediction = fit_predict(x[train][:, reduced_columns], y[train], x[test][:, reduced_columns], fit_seed, trees)
        loco_difference = (y[test]-reduced_prediction)**2-loss_original
        pvalues[1, entry] = mean_z(loco_difference)

        conditional = conditional_probability(x, scenario, target, context)
        candidate_x = original_x.copy()
        lower_risks = 0
        for _ in range(k):
            candidate_x[:, target_position] = rng.binomial(1, conditional)
            _, candidate_prediction = fit_predict(candidate_x[train], y[train], candidate_x[test], fit_seed, trees)
            candidate_risk = np.mean((y[test]-candidate_prediction)**2)
            lower_risks += candidate_risk <= original_risk + 1e-14
        pvalues[0, entry] = (1+lower_risks)/(k+1)

        differences = []
        for _ in range(20):
            candidate_test = original_x[test].copy()
            candidate_test[:, target_position] = rng.binomial(1, conditional[test])
            differences.append((y[test]-original.predict(candidate_test))**2-loss_original)
        pvalues[2, entry] = mean_z(np.mean(differences, axis=0))

        marginal_train = original_x[train].copy()
        marginal_train[:, target_position] = rng.permutation(marginal_train[:, target_position])
        altered, _ = fit_predict(marginal_train, y[train], original_x[test], fit_seed+1, trees)
        original_trees = np.array([tree.predict(original_x[test]) for tree in original.estimators_])
        altered_trees = np.array([tree.predict(original_x[test]) for tree in altered.estimators_])
        pvalues[3, entry] = coleman_p(original_trees, altered_trees, y[test], rng, 999)
        details.append((original_risk, float(np.mean(loco_difference))))
    elapsed = time.perf_counter()-started
    records = []
    for method, label in enumerate(METHODS):
        decisions = holm(pvalues[method])
        for entry, (target, context) in enumerate(ENTRIES):
            records.append(dict(scenario=scenario,n=n,dataset=dataset,method=label,entry=entry,target=target,
                context=','.join(map(str,context))+';W30',p_features=len(context)+31,J=known_gains[entry],
                is_null=known_gains[entry]==0,p_value=pvalues[method,entry],holm_reject=int(decisions[entry]),
                original_brier=details[entry][0],loco_mean=details[entry][1],seconds=elapsed))
    return records


def summary(output):
    data = pd.concat([pd.read_csv(p) for p in sorted((output/'datasets').glob('*.csv'))],ignore_index=True)
    data.to_csv(output/'decisions.csv',index=False)
    rows=[]
    for (scenario,n,method), group in data.groupby(['scenario','n','method']):
        count=group.dataset.nunique()
        errors=int(group[group.is_null].groupby('dataset').holm_reject.max().sum())
        primary=group[group.entry==0]
        hits=int(primary.holm_reject.sum())
        rows.append(dict(scenario=scenario,n=n,method=method,datasets=count,false_datasets=errors,fwer=errors/count,
            fwer_upper=float(beta.ppf(1-.05/3,errors+1,count-errors)) if errors<count else 1.,
            primary_power=hits/count if scenario!='global_null' else None,
            primary_lower=float(beta.ppf(.05/3,hits,count-hits+1)) if hits else 0.,
            mean_signal_detection=group[~group.is_null].holm_reject.mean(),original_brier=group.original_brier.mean()))
    result=pd.DataFrame(rows)
    result.to_csv(output/'summary.csv',index=False)
    entries=data.groupby(['scenario','n','method','entry','J','is_null'],as_index=False).agg(rejections=('holm_reject','sum'),rate=('holm_reject','mean'),datasets=('dataset','nunique'))
    entries.to_csv(output/'entries.csv',index=False)
    print(result.to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replicates',type=int,default=400)
    parser.add_argument('--trees',type=int,default=32)
    parser.add_argument('--replacements',type=int,default=79)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--seed',type=int,default=67722801)
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    if args.timing:
        started=time.perf_counter()
        evaluate((1,0,17,args.trees,args.replacements))
        print('Development timing only, seconds',time.perf_counter()-started,flush=True)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'datasets').mkdir()
    real=source_data()
    np.save(args.output/'W30.npy',real)
    manifest=dict(replicates=args.replicates,trees=args.trees,K=args.replacements,seed=args.seed,
        configurations=CONFIGS,family=ENTRIES,methods=METHODS,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        W30_sha256=hashlib.sha256((args.output/'W30.npy').read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    tasks=[(index,d,args.seed,args.trees,args.replacements) for index in range(len(CONFIGS)) for d in range(args.replicates)]
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index,rows in enumerate(pool.map(evaluate,tasks)):
            pd.DataFrame(rows).to_csv(args.output/'datasets'/f'{index:05d}.csv',index=False)
            if index%10==0: print(f'Saved {index+1}/{len(tasks)} datasets, seconds {time.perf_counter()-started:.0f}',flush=True)
    summary(args.output)


if __name__=='__main__':
    main()
