"""Test exact fit reuse on one fixed 64-row, four-column Gaussian dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from math import comb
from pathlib import Path
import platform
import sys
import threading
import time

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

import repeated_holdout_nullswap as core
from contextual_audit_core import sha256_file, stable_seed, write_json
from exp23_finite_control import gaussian_sample

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments" / "protocol" / "fixed_dataset_cache_check_v1.md"
VERSION = "fixed-dataset-cache-check-v1"
KEYS = ["repeat", "order", "target", "context"]
METRICS = ["risk_original", "risk_context", "risk_null", "delta", "G", "epsilon",
           "mse_original", "mse_context", "mse_null", "delta_mse", "G_mse", "epsilon_mse",
           "test_loss_diff_sd"]


def evaluate_direct(X, y, train, test, permutations, repeat, learner, learner_seed,
                    trees=100, binary=False, max_order=3):
    """Independent entry loop: refit all three arms for every directed entry."""
    for target in range(X.shape[1]):
        others = [j for j in range(X.shape[1]) if j != target]
        for order in range(1, min(max_order, X.shape[1])+1):
            for context in combinations(others, order-1):
                columns = tuple(sorted((*context, target)))
                original = X[train][:, columns]
                null = original.copy()
                position = columns.index(target)
                null[:, position] = original[permutations[target], position]
                ytr, yte = y[train], y[test]
                pf = core.predict(original, ytr, X[test][:, columns], columns,
                                  learner, learner_seed, trees, binary)
                pn = core.predict(null, ytr, X[test][:, columns], columns,
                                  learner, learner_seed, trees, binary)
                ps = core.predict(X[train][:, context], ytr, X[test][:, context], context,
                                  learner, learner_seed, trees, binary)
                lf, ln, ls = (yte-pf)**2, (yte-pn)**2, (yte-ps)**2
                mf, mn, ms = float(lf.mean()), float(ln.mean()), float(ls.mean())
                rf, rn, rs = float(np.sqrt(mf)), float(np.sqrt(mn)), float(np.sqrt(ms))
                yield dict(repeat=repeat, order=order, target=target,
                           context=";".join(map(str, context)), columns=";".join(map(str, columns)),
                           learner_seed=learner_seed, n_train=len(train), n_test=len(test),
                           split_hash=core.array_hash(np.r_[train, test]),
                           permutation_hash=core.array_hash(permutations[target]),
                           risk_original=rf, risk_context=rs, risk_null=rn,
                           delta=rn-rf, G=rs-rf, epsilon=rs-rn,
                           mse_original=mf, mse_context=ms, mse_null=mn,
                           delta_mse=mn-mf, G_mse=ms-mf, epsilon_mse=ms-mn,
                           test_loss_diff_sd=float((ln-lf).std(ddof=1)))


def canonical(records):
    return pd.DataFrame(records).sort_values(KEYS).reset_index(drop=True)


def verify_records(frame, p, repeats, max_order):
    expected = {(r, k, j, ";".join(map(str, ctx)))
                for r in range(repeats) for k in range(1, min(p, max_order)+1)
                for j in range(p)
                for ctx in combinations([v for v in range(p) if v != j], k-1)}
    actual = set(frame[KEYS].itertuples(index=False, name=None))
    if len(frame) != len(expected) or actual != expected or frame.duplicated(KEYS).any():
        raise AssertionError("Missing, duplicate or undeclared target/context/repeat")
    if not np.isfinite(frame[METRICS].to_numpy()).all():
        raise AssertionError("Non-finite risk")
    if not (frame.groupby("repeat").split_hash.nunique() == 1).all():
        raise AssertionError("Entries used different splits")
    if not (frame.groupby(["repeat", "target"]).permutation_hash.nunique() == 1).all():
        raise AssertionError("Target permutation changed with context")
    for suffix in ("", "_mse"):
        np.testing.assert_allclose(frame["G"+suffix], frame["delta"+suffix]+frame["epsilon"+suffix], atol=1e-12)


def compare(left, right):
    pd.testing.assert_frame_equal(left.drop(columns=METRICS), right.drop(columns=METRICS), check_exact=True)
    np.testing.assert_allclose(left[METRICS], right[METRICS], rtol=0., atol=1e-12)
    return float(np.abs(left[METRICS].to_numpy()-right[METRICS].to_numpy()).max())


def run_variant(variant, X, y, train, test, permutations, order, seed):
    original_predict = core.predict
    counts, lock = {"fits": 0, "empty_predictions": 0}, threading.Lock()

    def counted(*args, **kwargs):
        with lock:
            counts["fits" if args[0].shape[1] else "empty_predictions"] += 1
        return original_predict(*args, **kwargs)

    def one(r):
        fn = evaluate_direct if variant == "direct" else core.evaluate_repeat
        return list(fn(X, y, train[r], test[r], permutations[r], r,
                       "ols", stable_seed(seed, "learner", r), binary=False, max_order=order))

    core.predict = counted
    start = time.perf_counter()
    try:
        if variant == "cached_parallel":
            with ThreadPoolExecutor(max_workers=4) as executor:
                chunks = list(executor.map(one, range(len(train))))
        else:
            chunks = [one(r) for r in range(len(train))]
    finally:
        core.predict = original_predict
    seconds = time.perf_counter()-start
    return canonical([row for chunk in chunks for row in chunk]), seconds, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026090825)
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    # Exactly one generated dataset, saved before any split evaluation.
    X, y, beta = gaussian_sample(64, 4, .2, np.random.default_rng(stable_seed(args.seed, "data")))
    train, test = core.make_splits(len(X), 20, args.seed)
    permutations = core.make_permutations(train.shape[1], X.shape[1], 20, args.seed)
    core.validate_inputs(X, y, train, test, permutations)
    np.savez_compressed(folder / "fixed_dataset.npz", X=X, y=y, beta=beta, row_ids=np.arange(len(X)))
    np.savez_compressed(folder / "split_plan.npz", train=train, test=test, permutations=permutations)
    sources = [Path(__file__), Path(core.__file__), Path(__file__).with_name("exp23_finite_control.py"),
               Path(__file__).with_name("contextual_audit_core.py"), PROTOCOL]
    manifest = dict(protocol_version=VERSION, seed=args.seed, n=64, p=4, b=.2,
                    n_train=38, n_test=26, repeats=20, orders_checked=[2, 3], learner="ols",
                    timed_rounds=7, parallel_workers=4, python=sys.version, numpy=np.__version__,
                    sklearn=sklearn.__version__, platform=platform.platform(), command=sys.argv,
                    source_sha256={p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in sources},
                    inputs_sha256={p.name: sha256_file(p) for p in folder.glob("*.npz")},
                    scope="Technical equivalence and timing check on one fixed dataset, not null calibration")
    write_json(folder / "manifest.json", manifest)
    # Fitting receives only persisted arrays. It cannot call the generator.
    with np.load(folder / "fixed_dataset.npz") as data:
        X, y = data["X"], data["y"]
    with np.load(folder / "split_plan.npz") as plan:
        train, test, permutations = plan["train"], plan["test"], plan["permutations"]
    for a in (X, y, train, test, permutations):
        a.flags.writeable = False
    before = [core.array_hash(a) for a in (X, y, train, test, permutations)]
    variants, reports, timing = ("direct", "cached", "cached_parallel"), [], []
    references = {}
    with threadpool_limits(limits=1):
        for order in (2, 3):
            expected_entries = core.entry_count(4, order)
            distinct_subsets = sum(comb(4, k) for k in range(1, order+1))
            counts_expected = {"direct": 20*(3*expected_entries-4),
                               "cached": 20*(distinct_subsets+expected_entries),
                               "cached_parallel": 20*(distinct_subsets+expected_entries)}
            frames = {}
            for variant in variants:
                frame, _, counts = run_variant(variant, X, y, train, test, permutations, order, args.seed)
                verify_records(frame, 4, 20, order)
                if counts["fits"] != counts_expected[variant]:
                    raise AssertionError("Fit count differs from exact work plan")
                frames[variant] = frame
                frame.to_csv(folder / f"order{order}_{variant}.csv", index=False)
            for variant in variants[1:]:
                diff = compare(frames["direct"], frames[variant])
                reports.append(dict(max_order=order, variant=variant, records=len(frames[variant]),
                                    maximum_absolute_difference=diff, nonempty_fits=counts_expected[variant],
                                    direct_nonempty_fits=counts_expected["direct"]))
            references[order] = frames["direct"]
            # Fixed seven rounds. Rotate execution order; never retain only the fastest round.
            for round_id in range(7):
                rotated = variants[round_id % 3:] + variants[:round_id % 3]
                for position, variant in enumerate(rotated):
                    frame, seconds, counts = run_variant(variant, X, y, train, test, permutations, order, args.seed)
                    compare(frames["direct"], frame)
                    if counts["fits"] != counts_expected[variant]:
                        raise AssertionError("Timed fit count changed")
                    timing.append(dict(max_order=order, round=round_id, position=position,
                                       variant=variant, seconds=seconds, **counts))
            desc = frames["cached"].groupby(["order", "target", "context"], dropna=False).agg(
                repeats=("delta", "size"), delta_mean=("delta", "mean"),
                delta_split_sd=("delta", "std"), delta_min=("delta", "min"),
                delta_max=("delta", "max"), G_mean=("G", "mean"),
                delta_mse_mean=("delta_mse", "mean"), G_mse_mean=("G_mse", "mean"))
            desc.to_csv(folder / f"order{order}_descriptive_summary.csv")
    compare(references[2], references[3][references[3].order <= 2].reset_index(drop=True))
    if before != [core.array_hash(a) for a in (X, y, train, test, permutations)]:
        raise AssertionError("Evaluation mutated the fixed inputs")
    for name, digest in manifest["inputs_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise AssertionError("Persisted data or split plan changed")
    times = pd.DataFrame(timing)
    times.to_csv(folder / "timings.csv", index=False)
    aggregate = times.groupby(["max_order", "variant"]).seconds.agg(["median", "min", "max"]).reset_index()
    aggregate.to_csv(folder / "timing_summary.csv", index=False)
    result = dict(complete=True, comparisons=reports, timing_summary=aggregate.to_dict("records"),
                  null_draws_per_target_per_repeat=1, n_fixed_datasets=1, repeats=20,
                  split_memberships_distinct=True, disjoint_within_split=True,
                  inputs_unchanged=True, order2_prefix_matches_order3=True,
                  uncertainty="Split SD and range are descriptive, not confidence intervals",
                  output_sha256={p.name: sha256_file(p) for p in folder.glob("*.csv")})
    write_json(folder / "completion.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
