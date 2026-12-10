"""Two fixed XOR datasets, twenty complete splits, exhaustive order-2 null-swap."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

import repeated_holdout_nullswap as core
from contextual_audit_core import sha256_file, stable_seed, write_json
from exp25_cache_equivalence import KEYS, verify_records

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments" / "protocol" / "fixed_dataset_xor_order2_v1.md"
VERSION = "fixed-dataset-xor-order2-v1"
SEED = 2026090828
CASES = {"xor_noise": 0., "xor_signal": .25}
LEARNERS = ("logistic", "rf_sqrt", "rf_pair")
N, P, REPEATS, ORDER, TREES, WORKERS = 128, 3, 20, 2, 100, 4


def fixed_data(seed=SEED):
    X = np.random.default_rng(stable_seed(seed, "inputs")).uniform(-1, 1, (N, P))
    u = np.random.default_rng(stable_seed(seed, "outcomes")).uniform(size=N)
    q = 2.*np.logical_xor(X[:, 0] > 0, X[:, 1] > 0)-1
    t = 2.*(X[:, 2] > 0)-1
    data = dict(X=X, outcome_uniform=u, row_ids=np.arange(N))
    for case, c in CASES.items():
        prob = .5 + .2*q + c*t
        data[f"prob_{case}"] = prob
        data[f"y_{case}"] = (u < prob).astype(int)
    return data


def bayes_j(target, context, c):
    if target not in range(P) or target in context or any(j not in range(P) for j in context):
        raise ValueError("Invalid target/context")
    if target == 2:
        return float(c*c)
    return .04 if 1-target in context else 0.


def software():
    return dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, platform=platform.platform())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"context": str, "columns": str})


def verify_manifest(folder, manifest):
    if manifest["protocol_version"] != VERSION or manifest["software"] != software():
        raise RuntimeError("Protocol or software changed")
    for name, digest in manifest["source_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"Source changed: {name}")
    for name, digest in manifest["input_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise RuntimeError(f"Input changed: {name}")


def load_inputs(folder):
    with np.load(folder / "fixed_datasets.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    with np.load(folder / "split_plan.npz") as saved:
        plan = {key: saved[key] for key in saved.files}
    for case in CASES:
        core.validate_inputs(data["X"], data[f"y_{case}"], **plan)
    for a in (*data.values(), *plan.values()):
        a.flags.writeable = False
    return data, plan


def task_path(folder, case, learner, repeat):
    return folder / "tasks" / f"{case}_{learner}_r{repeat:02d}.csv"


def checked_task(path, case, learner, repeat):
    receipt = read_json(path.with_suffix(".json"))
    if receipt != dict(complete=True, case=case, learner=learner, repeat=repeat,
                       records=9, fits=15, csv_sha256=sha256_file(path)):
        raise RuntimeError(f"Invalid task receipt: {path.name}")
    frame = read_records(path)
    if len(frame) != 9 or set(frame.repeat) != {repeat}:
        raise RuntimeError("Wrong task repetition")
    if set(frame.case) != {case} or set(frame.learner) != {learner}:
        raise RuntimeError("Wrong task case or learner")
    return frame


def evaluate_task(data, plan, case, learner, r):
    before = [core.array_hash(a) for a in (*data.values(), *plan.values())]
    original_predict, counter = core.predict, {"fits": 0}
    def counted(*args, **kwargs):
        counter["fits"] += int(args[0].shape[1] > 0)
        return original_predict(*args, **kwargs)
    core.predict = counted
    try:
        rows = list(core.evaluate_repeat(
            data["X"], data[f"y_{case}"], plan["train"][r], plan["test"][r],
            plan["permutations"][r], r, learner, stable_seed(SEED, "learner", r),
            trees=TREES, binary=True, max_order=ORDER))
    finally:
        core.predict = original_predict
    if before != [core.array_hash(a) for a in (*data.values(), *plan.values())]:
        raise RuntimeError("Evaluation changed saved inputs")
    if len(rows) != 9 or counter["fits"] != 15:
        raise RuntimeError("Wrong entry or fit count")
    for row in rows:
        context = tuple(int(j) for j in row["context"].split(";") if j != "")
        row.update(case=case, learner=learner, c=CASES[case],
                   J_brier=bayes_j(row["target"], context, CASES[case]))
    return pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)


def worker(folder, index, manifest):
    verify_manifest(folder, manifest)
    data, plan = load_inputs(folder)
    with threadpool_limits(limits=1):
        for r in range(index, REPEATS, WORKERS):
            for case in CASES:
                for learner in LEARNERS:
                    path = task_path(folder, case, learner, r)
                    if path.with_suffix(".json").exists():
                        checked_task(path, case, learner, r)
                        continue
                    frame = evaluate_task(data, plan, case, learner, r)
                    temporary = path.with_suffix(".csv.partial")
                    frame.to_csv(temporary, index=False)
                    temporary.replace(path)
                    write_json(path.with_suffix(".json"), dict(
                        complete=True, case=case, learner=learner, repeat=r,
                        records=9, fits=15, csv_sha256=sha256_file(path)))
            print(f"Worker {index}: repeat {r+1}/20 complete (all cases and learners)", flush=True)
    verify_manifest(folder, manifest)


def verify_panel(frame, plan):
    if len(frame) != 1080 or set(zip(frame.case, frame.learner)) != {
        (case, learner) for case in CASES for learner in LEARNERS
    }:
        raise AssertionError("Missing or undeclared panel configuration")
    for (case, learner), group in frame.groupby(["case", "learner"]):
        verify_records(group, P, REPEATS, ORDER)
        for row in group.itertuples(index=False):
            context = tuple(int(j) for j in row.context.split(";") if j != "")
            if (row.c != CASES[case] or row.n_train != 76 or row.n_test != 52
                    or row.learner_seed != stable_seed(SEED, "learner", row.repeat)
                    or row.columns != ";".join(map(str, sorted((*context, row.target))))):
                raise AssertionError("Wrong task design")
            if row.split_hash != core.array_hash(np.r_[plan["train"][row.repeat], plan["test"][row.repeat]]):
                raise AssertionError("Scores use a different split")
            if row.permutation_hash != core.array_hash(plan["permutations"][row.repeat, row.target]):
                raise AssertionError("Scores use a different permutation")
            if not np.isclose(row.J_brier, bayes_j(row.target, context, CASES[case]), atol=1e-15, rtol=0):
                raise AssertionError("Wrong population reference")
        for arm in ("original", "context", "null"):
            np.testing.assert_allclose(group[f"risk_{arm}"]**2, group[f"mse_{arm}"], atol=1e-12, rtol=0)
            if not group[f"mse_{arm}"].between(0, 1).all():
                raise AssertionError("Brier risk out of range")


def collect(folder, manifest, elapsed):
    verify_manifest(folder, manifest)
    _, plan = load_inputs(folder)
    paths = [task_path(folder, c, l, r) for c in CASES for l in LEARNERS for r in range(REPEATS)]
    if set((folder / "tasks").glob("*.csv")) != set(paths):
        raise RuntimeError("Missing or undeclared task files")
    parts = [checked_task(task_path(folder, c, l, r), c, l, r)
             for c in CASES for l in LEARNERS for r in range(REPEATS)]
    frame = pd.concat(parts, ignore_index=True).sort_values(["case", "learner", *KEYS]).reset_index(drop=True)
    verify_panel(frame, plan)
    frame.to_csv(folder / "records.csv", index=False)
    verify_panel(read_records(folder / "records.csv"), plan)
    paths += [p.with_suffix(".json") for p in paths] + [folder / "records.csv"]
    done = dict(complete=True, records=len(frame), tasks=120, fits=1800,
                last_invocation_seconds=elapsed, inputs_unchanged=True,
                output_sha256={p.relative_to(folder).as_posix(): sha256_file(p) for p in paths})
    write_json(folder / "completion.json", done)
    print(json.dumps({k: v for k, v in done.items() if k != "output_sha256"}, indent=2), flush=True)


def launch_workers(folder):
    handles, processes = [], []
    try:
        for idx in range(WORKERS):
            handle = (folder / f"worker_{idx}.log").open("a", encoding="utf-8")
            handles.append(handle)
            processes.append(subprocess.Popen(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                 "--output-dir", str(folder), "--worker-index", str(idx)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        codes = [process.wait() for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
        for handle in handles:
            handle.close()
    if any(codes):
        write_json(folder / f"failure_{time.time_ns()}.json", dict(exit_codes=codes))
        raise RuntimeError("Worker failure; all logs and completed tasks retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker-index", type=int, choices=range(WORKERS))
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.relative_to(ROOT)
    start = time.perf_counter()
    if args.worker_index is not None:
        worker(folder, args.worker_index, read_json(folder / "manifest.json"))
        return
    if args.resume:
        manifest = read_json(folder / "manifest.json")
        verify_manifest(folder, manifest)
        if (folder / "completion.json").exists():
            done = read_json(folder / "completion.json")
            for name, digest in done["output_sha256"].items():
                if sha256_file(folder / name) != digest:
                    raise RuntimeError(f"Changed completed output: {name}")
            if not done["complete"]:
                raise RuntimeError("Invalid completion marker")
            print("Run already complete; verified hashes; no fits or data generation.", flush=True)
            return
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "tasks").mkdir()
        np.savez_compressed(folder / "fixed_datasets.npz", **fixed_data())
        train, test = core.make_splits(N, REPEATS, SEED)
        permutations = core.make_permutations(train.shape[1], P, REPEATS, SEED)
        np.savez_compressed(folder / "split_plan.npz", train=train, test=test, permutations=permutations)
        load_inputs(folder)
        sources = [Path(__file__), PROTOCOL, Path(core.__file__)] + [Path(__file__).with_name(n)
            for n in ("contextual_audit_core.py", "exp25_cache_equivalence.py", "exp23_finite_control.py")]
        manifest = dict(protocol_version=VERSION, seed=SEED, n=N, p=P, n_train=76, n_test=52,
                        repeats=REPEATS, max_order=ORDER, trees=TREES, workers=WORKERS,
                        cases=CASES, learners=list(LEARNERS), software=software(), command=sys.argv,
                        shared_X_and_outcome_uniform=True, independent_dataset_replicates=False,
                        source_sha256={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources},
                        input_sha256={p.name: sha256_file(p) for p in folder.glob("*.npz")})
        write_json(folder / "manifest.json", manifest)
    print("Fixed data and split plan verified. Starting four workers; 120 tasks, 1080 records.", flush=True)
    launch_workers(folder)
    collect(folder, manifest, time.perf_counter()-start)


if __name__ == "__main__":
    main()
