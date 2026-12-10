"""Extend the saved XOR map through order 3 and verify its full order-2 prefix."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy
import threadpoolctl
from threadpoolctl import threadpool_limits

import exp28_fixed_xor_order2 as base
import repeated_holdout_nullswap as core
from contextual_audit_core import sha256_file, stable_seed, write_json
from exp25_cache_equivalence import KEYS, METRICS, canonical, compare, verify_records

ROOT = base.ROOT
PROTOCOL = ROOT / "experiments" / "protocol" / "fixed_dataset_xor_order3_v1.md"
VERSION = "fixed-dataset-xor-order3-v1"
WORKERS = 2


def software():
    return base.software() | dict(scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__)


def verify_reference(reference):
    base.verify_manifest(reference, base.read_json(reference / "manifest.json"))
    done = base.read_json(reference / "completion.json")
    if not done["complete"] or (done["records"], done["tasks"], done["fits"]) != (1080, 120, 1800):
        raise RuntimeError("Order-2 reference is incomplete")
    for name, digest in done["output_sha256"].items():
        if sha256_file(reference / name) != digest:
            raise RuntimeError(f"Changed order-2 output: {name}")


def verify_manifest(manifest):
    if manifest["protocol_version"] != VERSION or manifest["software"] != software():
        raise RuntimeError("Version or software changed")
    for name, digest in {**manifest["source_sha256"], **manifest["input_sha256"]}.items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"Changed source/input: {name}")
    verify_reference(ROOT / manifest["reference_dir"])


def evaluate_task(data, plan, case, learner, r, trees=100):
    before = [core.array_hash(a) for a in (*data.values(), *plan.values())]
    original_predict, counter = core.predict, {"fits": 0}
    def counted(*args, **kwargs):
        counter["fits"] += int(args[0].shape[1] > 0)
        return original_predict(*args, **kwargs)
    core.predict = counted
    try:
        rows = list(core.evaluate_repeat(
            data["X"], data[f"y_{case}"], plan["train"][r], plan["test"][r],
            plan["permutations"][r], r, learner, stable_seed(base.SEED, "learner", r),
            trees=trees, binary=True, max_order=3))
    finally:
        core.predict = original_predict
    if before != [core.array_hash(a) for a in (*data.values(), *plan.values())]:
        raise RuntimeError("Evaluation changed inputs")
    if len(rows) != 12 or counter["fits"] != 19:
        raise RuntimeError("Wrong exhaustive entry or fit count")
    for row in rows:
        ctx = tuple(int(j) for j in row["context"].split(";") if j)
        row.update(case=case, learner=learner, c=base.CASES[case],
                   J_brier=base.bayes_j(row["target"], ctx, base.CASES[case]))
    return canonical(rows)


def check_prefix(frame, reference):
    prefix = frame[frame.order <= 2]
    maximum = 0.
    for case in base.CASES:
        for learner in base.LEARNERS:
            left = reference[(reference.case == case) & (reference.learner == learner)]
            right = prefix[(prefix.case == case) & (prefix.learner == learner)]
            maximum = max(maximum, compare(canonical(left.to_dict("records")), canonical(right.to_dict("records"))))
    return maximum


def verify_panel(frame, plan):
    if len(frame) != 1440:
        raise AssertionError("Wrong total record count")
    base.verify_panel(frame[frame.order <= 2], plan)
    if set(zip(frame.case, frame.learner)) != {(c, l) for c in base.CASES for l in base.LEARNERS}:
        raise AssertionError("Unknown case or learner")
    for (case, learner), group in frame.groupby(["case", "learner"]):
        verify_records(group, 3, 20, 3)
        for row in group[group.order == 3].itertuples(index=False):
            ctx = tuple(j for j in range(3) if j != row.target)
            if (row.columns != "0;1;2" or row.context != ";".join(map(str, ctx))
                    or row.c != base.CASES[case] or row.n_train != 76 or row.n_test != 52
                    or row.learner_seed != stable_seed(base.SEED, "learner", row.repeat)):
                raise AssertionError("Wrong order-3 design")
            if not np.isclose(row.J_brier, base.bayes_j(row.target, ctx, base.CASES[case]), atol=1e-15, rtol=0):
                raise AssertionError("Wrong order-3 population reference")
        # verify_records also links the triple split/permutation hashes to the checked prefix.
        for arm in ("original", "context", "null"):
            np.testing.assert_allclose(group[f"risk_{arm}"]**2, group[f"mse_{arm}"], atol=1e-12, rtol=0)
            if not group[f"mse_{arm}"].between(0, 1).all():
                raise AssertionError("Invalid Brier risk")


def read_task(path, case, learner, r):
    receipt = base.read_json(path.with_suffix(".json"))
    if receipt != dict(complete=True, case=case, learner=learner, repeat=r, records=12,
                       fits=19, csv_sha256=sha256_file(path)):
        raise RuntimeError("Invalid task receipt")
    frame = base.read_records(path)
    if len(frame) != 12 or set(frame.case) != {case} or set(frame.learner) != {learner} or set(frame.repeat) != {r}:
        raise RuntimeError("Wrong task identity")
    return frame


def worker(folder, index, manifest):
    verify_manifest(manifest)
    data, plan = base.load_inputs(ROOT / manifest["reference_dir"])
    with threadpool_limits(limits=1):
        for r in range(index, 20, WORKERS):
            for case in base.CASES:
                for learner in base.LEARNERS:
                    path = base.task_path(folder, case, learner, r)
                    if path.with_suffix(".json").exists():
                        read_task(path, case, learner, r)
                        continue
                    frame = evaluate_task(data, plan, case, learner, r)
                    temporary = path.with_suffix(".csv.partial")
                    frame.to_csv(temporary, index=False)
                    temporary.replace(path)
                    write_json(path.with_suffix(".json"), dict(complete=True, case=case, learner=learner,
                               repeat=r, records=12, fits=19, csv_sha256=sha256_file(path)))
            print(f"Worker {index}: repeat {r+1}/20 complete", flush=True)
    verify_manifest(manifest)


def collect(folder, manifest, elapsed):
    verify_manifest(manifest)
    reference = ROOT / manifest["reference_dir"]
    _, plan = base.load_inputs(reference)
    paths = [base.task_path(folder, c, l, r) for c in base.CASES for l in base.LEARNERS for r in range(20)]
    if set((folder / "tasks").glob("*.csv")) != set(paths):
        raise RuntimeError("Missing or unexpected task files")
    parts = [read_task(base.task_path(folder, c, l, r), c, l, r)
             for c in base.CASES for l in base.LEARNERS for r in range(20)]
    frame = pd.concat(parts, ignore_index=True).sort_values(["case", "learner", *KEYS]).reset_index(drop=True)
    verify_panel(frame, plan)
    ref = base.read_records(reference / "records.csv")
    difference = check_prefix(frame, ref)
    frame.to_csv(folder / "records.csv", index=False)
    saved = base.read_records(folder / "records.csv")
    verify_panel(saved, plan)
    saved_difference = check_prefix(saved, ref)
    paths += [p.with_suffix(".json") for p in paths] + [folder / "records.csv"]
    done = dict(complete=True, records=1440, new_order3_records=360, prefix_records=1080,
                tasks=120, fits_in_valid_tasks=2280, prefix_maximum_absolute_difference=difference,
                saved_prefix_maximum_absolute_difference=saved_difference, n_new_datasets=0,
                last_invocation_seconds=elapsed, inputs_unchanged=True,
                output_sha256={p.relative_to(folder).as_posix(): sha256_file(p) for p in paths})
    write_json(folder / "completion.json", done)
    print({k: v for k, v in done.items() if k != "output_sha256"}, flush=True)


def launch_workers(folder):
    handles, processes = [], []
    try:
        for idx in range(WORKERS):
            log = (folder / f"worker_{idx}.log").open("a", encoding="utf-8")
            handles.append(log)
            processes.append(subprocess.Popen(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--output-dir", str(folder),
                 "--worker-index", str(idx)], cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        codes = [p.wait() for p in processes]
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()
        for log in handles:
            log.close()
    if any(codes):
        write_json(folder / f"failure_{time.time_ns()}.json", dict(exit_codes=codes))
        raise RuntimeError("Worker failure; keep logs and resume unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker-index", type=int, choices=range(WORKERS))
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.relative_to(ROOT)
    start = time.perf_counter()
    if args.worker_index is not None:
        worker(folder, args.worker_index, base.read_json(folder / "manifest.json"))
        return
    if args.resume:
        manifest = base.read_json(folder / "manifest.json")
        verify_manifest(manifest)
        if (folder / "completion.json").exists():
            done = base.read_json(folder / "completion.json")
            if not done["complete"]:
                raise RuntimeError("Invalid completion marker")
            for name, digest in done["output_sha256"].items():
                if sha256_file(folder / name) != digest:
                    raise RuntimeError(f"Changed output: {name}")
            print("Already complete; all hashes verified; no new fits.", flush=True)
            return
    else:
        if args.reference_dir is None:
            raise ValueError("Require a complete order-2 reference")
        reference = args.reference_dir.resolve()
        verify_reference(reference)
        sources = [Path(__file__), PROTOCOL, Path(base.__file__)]
        source_hashes = base.read_json(reference / "manifest.json")["source_sha256"].copy()
        source_hashes.update({p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources})
        inputs = [reference / name for name in ("manifest.json", "completion.json", "records.csv",
                                                "fixed_datasets.npz", "split_plan.npz")]
        manifest = dict(protocol_version=VERSION, reference_dir=reference.relative_to(ROOT).as_posix(),
                        max_order=3, workers=WORKERS, seed=base.SEED, n_new_datasets=0,
                        software=software(), command=sys.argv, source_sha256=source_hashes,
                        input_sha256={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in inputs})
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "tasks").mkdir()
        write_json(folder / "manifest.json", manifest)
    print("Saved inputs verified. Two workers, twenty complete repeats, exhaustive order<=3.", flush=True)
    launch_workers(folder)
    collect(folder, manifest, time.perf_counter()-start)


if __name__ == "__main__":
    main()
