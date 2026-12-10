"""Observed null-swap over independent XOR datasets and repeated 60/40 splits."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

import repeated_holdout_nullswap as core
from contextual_audit_core import sha256_file, stable_seed, write_json
from exp25_cache_equivalence import KEYS, verify_records
import exp28_fixed_xor_order2 as fixed


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments" / "protocol" / "outer_dgp_xor_order3_v1.md"
VERSION = "outer-dgp-xor-order3-v1"
SEED = 2026090930
CASES = fixed.CASES
LEARNERS = fixed.LEARNERS
N, P, REPEATS, ORDER, TREES, WORKERS = 128, 3, 20, 3, 100, 4
OUTER_DATASETS = 100
ROWS_PER_TASK = REPEATS * 12
FITS_PER_TASK = REPEATS * 19


def software():
    return dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, platform=platform.platform())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"context": str, "columns": str})


def outer_data(dataset):
    """One fresh outer DGP draw; paired cases share its X rows and uniforms."""
    X = np.random.default_rng(stable_seed(SEED, "inputs", dataset)).uniform(-1, 1, (N, P))
    u = np.random.default_rng(stable_seed(SEED, "outcomes", dataset)).uniform(size=N)
    q = 2.*np.logical_xor(X[:, 0] > 0, X[:, 1] > 0)-1
    t = 2.*(X[:, 2] > 0)-1
    result = dict(X=X, outcome_uniform=u, row_ids=np.arange(N))
    for case, c in CASES.items():
        probability = .5 + .2*q + c*t
        result[f"prob_{case}"] = probability
        result[f"y_{case}"] = (u < probability).astype(int)
    return result


def make_inputs(n_datasets):
    if n_datasets < 2:
        raise ValueError("Require at least two independent outer datasets")
    datasets = [outer_data(b) for b in range(n_datasets)]
    keys = datasets[0].keys()
    data = {key: np.stack([item[key] for item in datasets]) for key in keys}
    plans = []
    for b in range(n_datasets):
        train, test = core.make_splits(N, REPEATS, stable_seed(SEED, "splits", b))
        permutations = core.make_permutations(train.shape[1], P, REPEATS,
                                              stable_seed(SEED, "permutations", b))
        plans.append((train, test, permutations))
    plan = dict(train=np.stack([item[0] for item in plans]),
                test=np.stack([item[1] for item in plans]),
                permutations=np.stack([item[2] for item in plans]))
    validate_saved_inputs(data, plan)
    return data, plan


def validate_saved_inputs(data, plan):
    if data["X"].shape[1:] != (N, P):
        raise ValueError("Wrong saved X shape")
    n_datasets = len(data["X"])
    expected = (n_datasets, REPEATS, 3*N//5)
    if plan["train"].shape != expected or plan["test"].shape != (n_datasets, REPEATS, N-3*N//5):
        raise ValueError("Wrong saved split shape")
    if plan["permutations"].shape != (n_datasets, REPEATS, P, 3*N//5):
        raise ValueError("Wrong saved permutation shape")
    for b in range(n_datasets):
        for case in CASES:
            core.validate_inputs(data["X"][b], data[f"y_{case}"][b],
                                 plan["train"][b], plan["test"][b], plan["permutations"][b])
        if not np.allclose(data["prob_xor_noise"][b], .5 + .2*(2.*np.logical_xor(
                data["X"][b, :, 0] > 0, data["X"][b, :, 1] > 0)-1)):
            raise ValueError("Wrong XOR noise DGP")
        for case, c in CASES.items():
            q = 2.*np.logical_xor(data["X"][b, :, 0] > 0, data["X"][b, :, 1] > 0)-1
            t = 2.*(data["X"][b, :, 2] > 0)-1
            probability = .5 + .2*q + c*t
            if (not np.allclose(data[f"prob_{case}"][b], probability)
                    or not np.array_equal(data[f"y_{case}"][b],
                                          (data["outcome_uniform"][b] < probability).astype(int))):
                raise ValueError("Wrong saved response")
    if len({core.array_hash(data["X"][b]) for b in range(n_datasets)}) != n_datasets:
        raise ValueError("Outer datasets are not distinct")


def load_inputs(folder):
    with np.load(folder / "datasets.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    with np.load(folder / "split_plan.npz") as saved:
        plan = {key: saved[key] for key in saved.files}
    validate_saved_inputs(data, plan)
    for array in (*data.values(), *plan.values()):
        array.flags.writeable = False
    return data, plan


def task_path(folder, dataset, case, learner):
    return folder / "tasks" / f"d{dataset:03d}_{case}_{learner}.csv"


def evaluate_task(data, plan, dataset, case, learner):
    X, y = data["X"][dataset], data[f"y_{case}"][dataset]
    task_plan = {key: value[dataset] for key, value in plan.items()}
    before = [core.array_hash(value) for value in (X, y, *task_plan.values())]
    original_predict, counter = core.predict, {"fits": 0}

    def counted(*args, **kwargs):
        counter["fits"] += int(args[0].shape[1] > 0)
        return original_predict(*args, **kwargs)

    core.predict = counted
    try:
        rows = []
        for r in range(REPEATS):
            rows.extend(core.evaluate_repeat(
                X, y, task_plan["train"][r], task_plan["test"][r], task_plan["permutations"][r],
                r, learner, stable_seed(SEED, "learner", dataset, r), trees=TREES,
                binary=True, max_order=ORDER))
    finally:
        core.predict = original_predict
    if before != [core.array_hash(value) for value in (X, y, *task_plan.values())]:
        raise RuntimeError("Evaluation changed a saved input")
    if len(rows) != ROWS_PER_TASK or counter["fits"] != FITS_PER_TASK:
        raise RuntimeError("Wrong exhaustive entry or fit count")
    for row in rows:
        context = tuple(int(value) for value in row["context"].split(";") if value)
        row.update(dataset=dataset, case=case, learner=learner, c=CASES[case],
                   J_brier=fixed.bayes_j(row["target"], context, CASES[case]))
    return pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)


def checked_task(path, dataset, case, learner):
    receipt = read_json(path.with_suffix(".json"))
    expected = dict(complete=True, dataset=dataset, case=case, learner=learner,
                    records=ROWS_PER_TASK, fits=FITS_PER_TASK, csv_sha256=sha256_file(path))
    if receipt != expected:
        raise RuntimeError(f"Invalid task receipt: {path.name}")
    frame = read_records(path)
    if (len(frame) != ROWS_PER_TASK or set(frame.dataset) != {dataset}
            or set(frame.case) != {case} or set(frame.learner) != {learner}):
        raise RuntimeError("Wrong task identity")
    return frame


def verify_panel(frame, plan, n_datasets):
    expected_records = n_datasets * len(CASES) * len(LEARNERS) * ROWS_PER_TASK
    if len(frame) != expected_records:
        raise AssertionError("Wrong total record count")
    if set(zip(frame.case, frame.learner)) != {(case, learner) for case in CASES for learner in LEARNERS}:
        raise AssertionError("Unknown case or learner")
    for (dataset, case, learner), group in frame.groupby(["dataset", "case", "learner"]):
        verify_records(group, P, REPEATS, ORDER)
        if not group.J_brier.notna().all() or not group.delta_mse.between(-1, 1).all():
            raise AssertionError("Invalid reference or Brier contrast")
        for row in group.itertuples(index=False):
            context = tuple(int(value) for value in row.context.split(";") if value)
            if (row.n_train != 76 or row.n_test != 52 or row.c != CASES[case]
                    or row.learner_seed != stable_seed(SEED, "learner", int(dataset), int(row.repeat))
                    or row.columns != ";".join(map(str, sorted((*context, row.target))))):
                raise AssertionError("Wrong task design")
            if row.split_hash != core.array_hash(np.r_[plan["train"][dataset, row.repeat], plan["test"][dataset, row.repeat]]):
                raise AssertionError("Wrong split identity")
            if row.permutation_hash != core.array_hash(plan["permutations"][dataset, row.repeat, row.target]):
                raise AssertionError("Wrong permutation identity")
            if not np.isclose(row.J_brier, fixed.bayes_j(row.target, context, CASES[case]), atol=1e-15, rtol=0):
                raise AssertionError("Wrong DGP reference")
        for arm in ("original", "context", "null"):
            np.testing.assert_allclose(group[f"risk_{arm}"]**2, group[f"mse_{arm}"], atol=1e-12, rtol=0)


def verify_manifest(folder, manifest):
    if manifest["protocol_version"] != VERSION or manifest["software"] != software():
        raise RuntimeError("Version or software changed")
    for name, digest in manifest["source_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"Changed source: {name}")
    for name, digest in manifest["input_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise RuntimeError(f"Changed input: {name}")


def worker(folder, index, manifest):
    verify_manifest(folder, manifest)
    data, plan = load_inputs(folder)
    n_datasets = manifest["outer_datasets"]
    with threadpool_limits(limits=1):
        for dataset in range(index, n_datasets, WORKERS):
            for case in CASES:
                for learner in LEARNERS:
                    path = task_path(folder, dataset, case, learner)
                    if path.with_suffix(".json").exists():
                        checked_task(path, dataset, case, learner)
                        continue
                    frame = evaluate_task(data, plan, dataset, case, learner)
                    temporary = path.with_suffix(".csv.partial")
                    frame.to_csv(temporary, index=False)
                    temporary.replace(path)
                    write_json(path.with_suffix(".json"), dict(
                        complete=True, dataset=dataset, case=case, learner=learner,
                        records=ROWS_PER_TASK, fits=FITS_PER_TASK, csv_sha256=sha256_file(path)))
            print(f"Worker {index}: dataset {dataset+1}/{n_datasets} complete", flush=True)
    verify_manifest(folder, manifest)


def launch_workers(folder):
    handles, processes = [], []
    try:
        for index in range(WORKERS):
            handle = (folder / f"worker_{index}.log").open("a", encoding="utf-8")
            handles.append(handle)
            processes.append(subprocess.Popen(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--output-dir", str(folder),
                 "--worker-index", str(index)], cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT,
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
        raise RuntimeError("Worker failure; completed tasks and logs remain for resume")


def collect(folder, manifest, elapsed):
    verify_manifest(folder, manifest)
    _, plan = load_inputs(folder)
    n_datasets = manifest["outer_datasets"]
    paths = [task_path(folder, b, case, learner) for b in range(n_datasets)
             for case in CASES for learner in LEARNERS]
    if set((folder / "tasks").glob("*.csv")) != set(paths):
        raise RuntimeError("Missing or unexpected task files")
    parts = [checked_task(task_path(folder, b, case, learner), b, case, learner)
             for b in range(n_datasets) for case in CASES for learner in LEARNERS]
    frame = pd.concat(parts, ignore_index=True).sort_values(["dataset", "case", "learner", *KEYS]).reset_index(drop=True)
    verify_panel(frame, plan, n_datasets)
    frame.to_csv(folder / "records.csv", index=False)
    saved = read_records(folder / "records.csv")
    verify_panel(saved, plan, n_datasets)
    paths += [path.with_suffix(".json") for path in paths] + [folder / "records.csv"]
    done = dict(complete=True, outer_datasets=n_datasets, records=len(frame), tasks=len(parts),
                fits_in_valid_tasks=len(parts)*FITS_PER_TASK, repeats=REPEATS,
                entries_per_case_learner=12, inputs_unchanged=True,
                last_invocation_seconds=elapsed,
                output_sha256={path.relative_to(folder).as_posix(): sha256_file(path) for path in paths})
    write_json(folder / "completion.json", done)
    print(json.dumps({key: value for key, value in done.items() if key != "output_sha256"}, indent=2), flush=True)


def initialise(folder, n_datasets):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "tasks").mkdir()
    data, plan = make_inputs(n_datasets)
    np.savez_compressed(folder / "datasets.npz", **data)
    np.savez_compressed(folder / "split_plan.npz", **plan)
    load_inputs(folder)
    sources = [Path(__file__), PROTOCOL, Path(core.__file__), Path(fixed.__file__),
               Path(__file__).with_name("contextual_audit_core.py"),
               Path(__file__).with_name("exp25_cache_equivalence.py")]
    manifest = dict(protocol_version=VERSION, seed=SEED, outer_datasets=n_datasets,
                    n=N, p=P, repeats=REPEATS, n_train=76, n_test=52, max_order=ORDER,
                    trees=TREES, workers=WORKERS, cases=CASES, learners=list(LEARNERS),
                    software=software(), command=sys.argv, independent_outer_datasets=True,
                    split_sampling="without replacement within each 60/40 partition",
                    source_sha256={path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sources},
                    input_sha256={path.name: sha256_file(path) for path in folder.glob("*.npz")})
    write_json(folder / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", type=int, default=OUTER_DATASETS)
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
            if not done["complete"]:
                raise RuntimeError("Invalid completion marker")
            for name, digest in done["output_sha256"].items():
                if sha256_file(folder / name) != digest:
                    raise RuntimeError(f"Changed completed output: {name}")
            print("Already complete; all hashes verified; no new fits.", flush=True)
            return
    else:
        manifest = initialise(folder, args.datasets)
    print(f"Saved {manifest['outer_datasets']} independent datasets; starting {WORKERS} workers.", flush=True)
    launch_workers(folder)
    collect(folder, manifest, time.perf_counter()-start)


if __name__ == "__main__":
    main()
