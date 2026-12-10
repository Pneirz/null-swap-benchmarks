"""Fixed independent evaluation, with exact truths and dataset-level records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import beta




SCENARIOS = ("global_null_dependent", "xor_noisy_copy", "xor_independent", "xor_exact_feature", "exact_response_copy")
STATES = np.array([[a, b, z] for a in (0, 1) for b in (0, 1) for z in (0, 1)], dtype=np.int64)
KEYS = [(j, tuple(c for bit, c in enumerate([i for i in range(3) if i != j]) if mask & (1 << bit))) for j in range(3) for mask in range(4)]


def holm_rejections(p_values: np.ndarray, alpha: float) -> np.ndarray:
    order = np.argsort(p_values)
    rejected = np.zeros(len(p_values), dtype=bool)
    for rank, index in enumerate(order):
        if p_values[index] <= alpha / (len(p_values) - rank):
            rejected[index] = True
        else:
            break
    return rejected


def law(scenario):
    q = {"global_null_dependent": Fraction(1, 5), "xor_noisy_copy": Fraction(1, 5), "xor_independent": Fraction(1, 2), "xor_exact_feature": Fraction(0)}.get(scenario)
    if scenario == "exact_response_copy":
        mass = [Fraction(int(z == (a ^ b)), 4) for a, b, z in STATES]
        response = [Fraction(int(a ^ b)) for a, b, z in STATES]
    else:
        mass = [(q if z != a else 1-q)/4 for a, b, z in STATES]
        response = [Fraction(1, 2) if scenario == "global_null_dependent" else Fraction(7 if a ^ b else 3, 10) for a, b, z in STATES]
    return mass, response


def exact_truth(scenario):
    mass, response = law(scenario)
    result = []
    for target, context in KEYS:
        gain = Fraction(0)
        conditional = []
        for i, state in enumerate(STATES):
            same_context = [s for s in range(8) if all(STATES[s, c] == state[c] for c in context)]
            total = sum(mass[s] for s in same_context)
            conditional.append(float(sum(mass[s] * int(STATES[s, target]) for s in same_context)/total) if total else 0.0)
            if not mass[i]:
                continue
            same_full = [s for s in same_context if STATES[s, target] == state[target]]
            full_mass = sum(mass[s] for s in same_full)
            mean_context = sum(mass[s]*response[s] for s in same_context)/total
            mean_full = sum(mass[s]*response[s] for s in same_full)/full_mass
            gain += mass[i]*(mean_full-mean_context)**2
        result.append((gain, np.array(conditional)))
    return result


def risks(candidates, context_codes, y, folds):
    """Laplace cell fits from sufficient counts, shared folds for every column."""
    n, columns = candidates.shape
    cells = 2 * (int(context_codes.max()) + 1)
    local_codes = context_codes[:, None]*2 + candidates
    indices = ((np.arange(columns)[None, :]*5 + folds[:, None])*cells + local_codes)*2 + y[:, None]
    counts = np.bincount(indices.ravel(), minlength=columns*5*cells*2).reshape(columns, 5, cells, 2)
    train_counts = counts.sum(axis=1, keepdims=True) - counts
    probability = (train_counts[..., 1]+1)/(train_counts.sum(axis=-1)+2)
    loss = (counts[..., 0]*probability**2 + counts[..., 1]*(1-probability)**2).sum(axis=(1, 2))/n
    return loss


def batch(task):
    scenario, n, first, count, root_seed = task
    mass, response = law(scenario)
    truth = exact_truth(scenario)
    null = np.array([g == 0 for g, p in truth])
    records = []
    for dataset in range(first, first+count):
        rng = np.random.default_rng(np.random.SeedSequence([root_seed, SCENARIOS.index(scenario), n, dataset]))
        state_ids = rng.choice(8, n, p=np.array(mass, dtype=float))
        x = STATES[state_ids]
        y = rng.binomial(1, np.array(response, dtype=float)[state_ids])
        folds = np.arange(n) % 5
        rng.shuffle(folds)
        p_values = np.zeros((2, 12))
        for entry, (target, context) in enumerate(KEYS):
            codes = np.zeros(n, dtype=np.int64)
            for c in context:
                codes = codes*2 + x[:, c]
            uniforms = rng.random((n, 479))
            for method, probability in enumerate((truth[entry][1][state_ids, None], np.full((n, 1), float(sum(mass[i]*int(STATES[i, target]) for i in range(8)))))):
                replacement = (uniforms < probability).astype(np.int64)
                candidates = np.column_stack((x[:, target], replacement))
                losses = risks(candidates, codes, y, folds)
                # Preserve conservative ties, including floating evaluation of identical fits.
                wins = np.sum(losses[1:] <= losses[0] + 1e-14)
                p_values[method, entry] = (1+int(wins))/480
        for method, label in enumerate(("conditional", "marginal")):
            rejected = holm_rejections(p_values[method], 0.05)
            for entry, (target, context) in enumerate(KEYS):
                records.append((scenario, n, dataset, label, target, ",".join(map(str, context)), float(truth[entry][0]), bool(null[entry]), p_values[method, entry], int(rejected[entry])))
    return records


FIELDS = ("scenario", "n", "dataset", "method", "target", "context", "J_brier", "is_null_exact", "p_value", "holm_reject")


def summarize(directory):
    import pandas as pd
    df = pd.concat([pd.read_csv(p, keep_default_na=False) for p in sorted((directory / "batches").glob("*.csv"))], ignore_index=True)
    df.to_csv(directory / "decisions.csv", index=False)
    summary = []
    entries = []
    for (scenario, n, method), group in df.groupby(["scenario", "n", "method"]):
        null = group[group.is_null_exact]
        fwer = null.groupby("dataset").holm_reject.max()
        replications = group.dataset.nunique()
        false = int(fwer.sum())
        upper = float(beta.ppf(1-.05/3, false+1, replications-false)) if false < replications else 1.0
        primary = group[(group.target == 0) & (group.context == "1")]
        hits = int(primary.holm_reject.sum())
        lower = float(beta.ppf(.05/3, hits, replications-hits+1)) if hits else 0.0
        signal = group[~group.is_null_exact]
        summary.append(dict(scenario=scenario,n=int(n),method=method,datasets=replications,false_datasets=false,fwer=false/replications,fwer_upper_98_333=upper,primary_power=hits/replications,primary_lower_98_333=lower,mean_signal_detection=float(signal.holm_reject.mean()) if len(signal) else None))
        for (target, context), cell in group.groupby(["target", "context"]):
            entries.append(dict(scenario=scenario,n=int(n),method=method,target=int(target),context=context,J_brier=float(cell.J_brier.iloc[0]),is_null_exact=bool(cell.is_null_exact.iloc[0]),rejections=int(cell.holm_reject.sum()),datasets=replications,rate=float(cell.holm_reject.mean())))
    pd.DataFrame(summary).to_csv(directory / "summary.csv", index=False)
    pd.DataFrame(entries).to_csv(directory / "entries.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=90471231)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "batches").mkdir(exist_ok=True)
    design = [(s, 512) for s in SCENARIOS] + [(s, 128) for s in SCENARIOS[:2]]
    manifest = dict(seed=args.seed,replicates=args.replicates,K=479,family_size=12,alpha=.05,design=design,truth="Fraction enumeration",primary="A given B at n512 noisy copy",source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inference="fixed independent evaluation after development pilots",criteria="Conditional FWER upper bounds <=.07 for null and noisy copy; primary power lower >=.80, each one-sided alpha .05/3")
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and list((args.output / "batches").glob("*.csv")):
        raise ValueError("Output already has datasets; choose a fresh directory")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tasks = [(s,n,start,min(20,args.replicates-start),args.seed) for s,n in design for start in range(0,args.replicates,20)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, records in enumerate(pool.map(batch,tasks)):
            with (args.output / "batches" / f"{index:04d}.csv").open("w", newline="", encoding="utf-8") as f:
                writer=csv.writer(f)
                writer.writerow(FIELDS)
                writer.writerows(records)
            if index % 10 == 0:
                print(f"Saved {index+1}/{len(tasks)} batches, {time.perf_counter()-started:.0f}s",flush=True)
    summarize(args.output)


if __name__ == "__main__":
    main()
