"""Run the two prespecified fixed-data C2 controls through order three."""

import argparse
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
PROTOCOL = ROOT / "experiments" / "protocol" / "fixed_global_null_and_copy_v1.md"
VERSION, SEED = "fixed-global-null-and-copy-v1", 2026090931
CASES, LEARNERS = ("global_null", "xor_exact_copy"), ("logistic", "rf_sqrt")
N, P, REPEATS, TREES = 128, 3, 20, 100


def make_case(case):
    rng = np.random.default_rng(stable_seed(SEED, "data", case))
    if case == "global_null":
        return rng.uniform(-1, 1, (N, P)), rng.binomial(1, .5, N)
    X = rng.uniform(-1, 1, (N, P))
    y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)
    X[:, 2] = y
    return X, y


def j(case, target, context):
    if case == "global_null":
        return 0.
    if target in (0, 1):
        return .25 if (1-target in context and 2 not in context) else 0.
    return 0. if {0, 1}.issubset(context) else .25


def inputs():
    result = {}
    for case in CASES:
        X, y = make_case(case)
        train, test = core.make_splits(N, REPEATS, stable_seed(SEED, "split", case))
        permutations = core.make_permutations(76, P, REPEATS, stable_seed(SEED, "null", case))
        core.validate_inputs(X, y, train, test, permutations)
        result.update({f"X_{case}": X, f"y_{case}": y, f"train_{case}": train,
                       f"test_{case}": test, f"permutations_{case}": permutations})
    return result


def evaluate(saved, case, learner):
    rows = []
    for r in range(REPEATS):
        rows.extend(core.evaluate_repeat(saved[f"X_{case}"], saved[f"y_{case}"],
            saved[f"train_{case}"][r], saved[f"test_{case}"][r], saved[f"permutations_{case}"][r],
            r, learner, stable_seed(SEED, "learner", case, r), trees=TREES, binary=True, max_order=3))
    for row in rows:
        context = tuple(int(x) for x in row["context"].split(";") if x)
        row.update(case=case, learner=learner, J_brier=j(case, row["target"], context))
    return pd.DataFrame(rows)


def verify(frame, saved):
    if len(frame) != len(CASES)*len(LEARNERS)*REPEATS*12:
        raise AssertionError("Wrong record count")
    for (case, learner), group in frame.groupby(["case", "learner"]):
        verify_records(group, P, REPEATS, 3)
        for row in group.itertuples(index=False):
            context = tuple(int(x) for x in row.context.split(";") if x)
            if (row.J_brier != j(case, row.target, context)
                    or row.learner_seed != stable_seed(SEED, "learner", case, int(row.repeat))):
                raise AssertionError("Wrong case design")
        for arm in ("original", "context", "null"):
            np.testing.assert_allclose(group[f"risk_{arm}"]**2, group[f"mse_{arm}"], atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--single", nargs=2, metavar=("CASE", "LEARNER"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); output = args.output_dir.resolve(); output.relative_to(ROOT)
    if args.single:
        case, learner = args.single
        if case not in CASES or learner not in LEARNERS:
            raise ValueError("Unknown task")
        with np.load(output / "datasets_and_plans.npz") as data:
            saved = {key: data[key] for key in data.files}
        path = output / "tasks" / f"{case}_{learner}.csv"
        if not path.exists():
            with threadpool_limits(limits=1):
                evaluate(saved, case, learner).to_csv(path, index=False)
        return
    start = time.perf_counter()
    if args.resume:
        if (output / "completion.json").exists():
            print("Already complete", flush=True); return
        with np.load(output / "datasets_and_plans.npz") as data:
            saved = {key: data[key] for key in data.files}
    else:
        output.mkdir(parents=True, exist_ok=False); saved = inputs()
        (output / "tasks").mkdir()
    np.savez_compressed(output / "datasets_and_plans.npz", **saved)
    sources = [Path(__file__), Path(core.__file__), PROTOCOL, Path(__file__).with_name("contextual_audit_core.py"), Path(__file__).with_name("exp25_cache_equivalence.py")]
    write_json(output / "manifest.json", dict(protocol_version=VERSION, seed=SEED, n=N, p=P, repeats=REPEATS,
        max_order=3, n_train=76, n_test=52, trees=TREES, cases=list(CASES), learners=list(LEARNERS),
        software=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, platform=platform.platform()),
        source_sha256={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources},
        input_sha256={"datasets_and_plans.npz": sha256_file(output / "datasets_and_plans.npz")}))
    jobs = []
    for case in CASES:
        for learner in LEARNERS:
            jobs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                "--output-dir", str(output), "--single", case, learner], cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
    if any(job.wait() for job in jobs):
        raise RuntimeError("A control task failed")
    frame = pd.concat([pd.read_csv(output / "tasks" / f"{case}_{learner}.csv", keep_default_na=False,
                dtype={"context": str}) for case in CASES for learner in LEARNERS], ignore_index=True)
    frame = frame.sort_values(["case", "learner", *KEYS]).reset_index(drop=True); verify(frame, saved)
    frame.to_csv(output / "records.csv", index=False)
    done = dict(complete=True, records=len(frame), fits=len(CASES)*len(LEARNERS)*REPEATS*19,
                seconds=time.perf_counter()-start, output_sha256={"records.csv": sha256_file(output / "records.csv")})
    write_json(output / "completion.json", done); print(done, flush=True)


if __name__ == "__main__":
    main()
