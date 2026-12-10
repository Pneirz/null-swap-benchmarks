"""E5: conditional rank test with refitting versus the holdout randomization test (HRT).

Paired comparison: in each dataset and entry, the same K replacement columns feed both
  * refit_rank: refit the learner on each candidate column (train rows), score on test rows;
  * hrt_rank: keep the original fit and score each candidate column on the test rows only
    (Tansey et al., 2022). Both use p = (1 + w) / (K + 1), ties to the null, Holm over four entries.

Parts reuse earlier designs unchanged except for seeds and the added N = 256 configurations:
  a  E1 design: frozen route A generator, exact law, pairwise learner.
  b  E2 design: W-dependent law, estimated from a separate unlabeled sample ('well').
  c  E3 design: learner chosen on a 25 % selection split, exact law, 300-tree forest candidate.
"""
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

import benchmark as base  # noqa: E402  frozen route A generator, exact laws, truths, holm
import benchmark_e2 as e2  # noqa: E402
import benchmark_e3 as e3  # noqa: E402

PARTS = {
    "a": (("global_null", 512), ("noisy_copy", 512), ("noisy_copy", 256)),
    "b": (("global_null", 512, 0.2), ("xor_noisy", 512, 0.2), ("xor_noisy", 256, 0.2)),
    "c": e3.CONFIGS,
}
ENTRIES = base.ENTRIES
METHODS = ("refit_rank", "hrt_rank")


def pairwise(x_train, y_train):
    return e2.fit(x_train, y_train)[0]


def paired_pvalues(fit_fn, orig, y, train, test, tpos, prob, k, rng):
    predict_orig = fit_fn(orig[train], y[train])
    risk = float(np.mean((y[test] - predict_orig(orig[test])) ** 2))
    cand = orig.copy()
    lower_refit = lower_hrt = 0
    for _ in range(k):
        cand[:, tpos] = rng.binomial(1, prob)
        refit = fit_fn(cand[train], y[train])
        lower_refit += np.mean((y[test] - refit(cand[test])) ** 2) <= risk + 1e-14
        lower_hrt += np.mean((y[test] - predict_orig(cand[test])) ** 2) <= risk + 1e-14
    return (1 + lower_refit) / (k + 1), (1 + lower_hrt) / (k + 1)


def evaluate(task):
    part, config_index, dataset, seed_root, k = task
    config = PARTS[part][config_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, config_index, dataset]))
    chosen_by_entry = [""] * len(ENTRIES)
    if part == "a":
        scenario, n = config
        x, y = base.generate(rng, scenario, n)
        known = base.truth(scenario)
    elif part == "b":
        scenario, n, q = config
        x, y = e2.generate(rng, scenario, n, q)
        x_unlabeled, _ = e2.generate(rng, scenario, e2.UNLABELED_N, q, with_y=False)
        known = e2.truth(scenario, q)
    else:
        scenario, n, q, form = config
        x, y = e3.generate(rng, scenario, n, q, form)
        known = e3.truth(scenario, q, form)
    order = rng.permutation(n)
    if part == "c":
        sel, rest = order[: n // 4], order[n // 4:]
        train, test = rest[: len(rest) // 2], rest[len(rest) // 2:]
    else:
        train, test = order[: n // 2], order[n // 2:]
    pvalues = np.zeros((len(METHODS), len(ENTRIES)))
    for entry, (target, context) in enumerate(ENTRIES):
        columns = [*context, *range(4, 34), target]
        tpos = len(columns) - 1
        orig = x[:, columns].copy()
        if part == "a":
            prob = base.conditional_probability(x, scenario, target, context)
            fit_fn = pairwise
        elif part == "b":
            prob = e2.fit_sampler(x_unlabeled, target, context, "well")(x)
            fit_fn = pairwise
        else:
            prob = e2.oracle_prob(x, q, target, context)
            chosen, _ = e3.select(orig[sel], y[sel], dataset + 1000 * entry + seed_root, rng)
            seed = int(rng.integers(0, 2**31 - 1))
            chosen_by_entry[entry] = chosen
            fit_fn = (lambda xt, yt, c=chosen, s=seed: e3.make_predictor(c, xt, yt, s)[0])
        pvalues[0, entry], pvalues[1, entry] = paired_pvalues(fit_fn, orig, y, train, test, tpos, prob, k, rng)
    records = []
    for method, label in enumerate(METHODS):
        decisions = base.holm(pvalues[method])
        for entry in range(len(ENTRIES)):
            records.append(dict(part=part, config=config_index, scenario=scenario, n=n, dataset=dataset,
                method=label, entry=entry, J=known[entry], is_null=known[entry] == 0,
                p_value=pvalues[method, entry], holm_reject=int(decisions[entry]), chosen=chosen_by_entry[entry]))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=tuple(PARTS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--replacements", type=int, default=79)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configs = PARTS[args.part]
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in {
        "e5": Path(__file__), "frozen_base": Path(base.__file__),
        "e2": Path(e2.__file__), "e3": Path(e3.__file__)}.items()}
    manifest = dict(part=args.part, seed=args.seed, replicates=args.replicates, K=args.replacements,
        configs=configs, entries=ENTRIES, methods=METHODS, sha256=hashes)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    tasks = [(args.part, c, d, args.seed, args.replacements) for c in range(len(configs)) for d in range(args.replicates)]
    started = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(evaluate, tasks)):
            records.extend(rows)
            if index % 100 == 0:
                print(f"Saved {index + 1}/{len(tasks)} datasets, seconds {time.perf_counter() - started:.0f}", flush=True)
    pd.DataFrame(records).to_csv(args.output / "decisions.csv", index=False)
    print(f"done seconds {time.perf_counter() - started:.0f}", flush=True)


if __name__ == "__main__":
    main()
