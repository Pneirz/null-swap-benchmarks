"""Step 5A: Multiplicity adjustment for Stage E5 McNemar tests + randomized tie-breaking sensitivity for sparse HRT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
REF_DIR = Path(__file__).resolve().parent.parent / "reference"
sys.path.insert(0, str(BENCH_DIR))
import benchmark as base  # noqa: E402
from fast_pairwise import PairwiseContextCache  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "runs" / "e5_formal"
SEED_ROOT = 202612104


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def analyze_archived_mcnemar(out_dir: Path) -> pd.DataFrame:
    rows = []
    for part in ("a", "b", "c"):
        path = REF_DIR / f"e5_{part}" / "decisions.csv.gz"
        df = pd.read_csv(path)
        for cfg in sorted(df["config"].unique()):
            if cfg == 0:
                continue
            sub = df[(df["config"] == cfg) & (df["entry"] == 0)]
            r = sub[sub["method"] == "refit_rank"].set_index("dataset")["holm_reject"]
            h = sub[sub["method"] == "hrt_rank"].set_index("dataset")["holm_reject"].reindex(r.index)
            n11 = int(((r == 1) & (h == 1)).sum())
            n10 = int(((r == 1) & (h == 0)).sum())
            n01 = int(((r == 0) & (h == 1)).sum())
            n00 = int(((r == 0) & (h == 0)).sum())
            p_raw = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            rows.append(
                dict(
                    part=part,
                    config=int(cfg),
                    scenario=str(sub["scenario"].iloc[0]),
                    n=int(sub["n"].iloc[0]),
                    n11=n11,
                    n10=n10,
                    n01=n01,
                    n00=n00,
                    diff_refit_minus_hrt=float((n10 - n01) / (n11 + n10 + n01 + n00)),
                    p_mcnemar_raw=p_raw,
                )
            )
    out = pd.DataFrame(rows)
    out["p_bonferroni_6"] = np.minimum(1.0, 6.0 * out["p_mcnemar_raw"])
    out["p_holm_6"] = holm_adjust(out["p_mcnemar_raw"].to_numpy())
    out.to_csv(out_dir / "mcnemar_adjusted.csv", index=False)
    return out


def eval_tie_dataset(task: tuple[int, int, int, int]) -> list[dict]:
    cfg_idx, dataset, seed_root, k = task
    configs = (("global_null", 256), ("noisy_copy", 256))
    scenario, n = configs[cfg_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, cfg_idx, dataset]))
    x, y = base.generate(rng, scenario, n)
    known = base.truth(scenario)
    order = rng.permutation(n)
    train, test = order[: n // 2], order[n // 2 :]

    methods = ("refit_rank", "hrt_conservative", "hrt_randomized")
    pvals = np.zeros((len(methods), len(base.ENTRIES)))
    all_ties_flags = np.zeros((2, len(base.ENTRIES)), dtype=int)  # refit vs hrt

    for entry, (target, context) in enumerate(base.ENTRIES):
        ctx_cols = [*context, *range(4, 34)]
        xs_tr = x[train][:, ctx_cols]
        xs_te = x[test][:, ctx_cols]
        c_tr = x[train, target].astype(float)
        c_te = x[test, target].astype(float)
        y_tr, y_te = y[train], y[test]

        cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
        pred_orig, _ = cache.fit_and_callable(c_tr, c_te)
        r0 = float(np.mean((y_te - pred_orig(c_te)) ** 2))
        prob = base.conditional_probability(x, scenario, target, context)

        draws = rng.binomial(1, prob[:, None], size=(n, k)).astype(float)
        refit_risks = np.empty(k, dtype=float)
        hrt_risks = np.empty(k, dtype=float)
        for draw_idx in range(k):
            d_tr = draws[train, draw_idx]
            d_te = draws[test, draw_idx]
            p_ref_te, _ = cache.fit_predict_test(d_tr, d_te)
            refit_risks[draw_idx] = float(np.mean((y_te - p_ref_te) ** 2))
            hrt_risks[draw_idx] = float(np.mean((y_te - pred_orig(d_te)) ** 2))

        # Refit conservative rank p-value
        w_ref = int(np.sum(refit_risks <= r0 + 1e-14))
        pvals[0, entry] = (1 + w_ref) / (k + 1)
        all_ties_flags[0, entry] = int(np.sum(np.abs(refit_risks - r0) <= 1e-14) == k)

        # HRT conservative vs exact randomized tie-breaking
        strict_less = int(np.sum(hrt_risks < r0 - 1e-14))
        ties = int(np.sum(np.abs(hrt_risks - r0) <= 1e-14))
        pvals[1, entry] = (1 + strict_less + ties) / (k + 1)
        u_tie = int(rng.integers(0, ties + 1)) if ties > 0 else 0
        pvals[2, entry] = (1 + strict_less + u_tie) / (k + 1)
        all_ties_flags[1, entry] = int(ties == k)

    recs = []
    for m_idx, m_name in enumerate(methods):
        decs = base.holm(pvals[m_idx])
        tie_row = all_ties_flags[0] if m_idx == 0 else all_ties_flags[1]
        for entry in range(len(base.ENTRIES)):
            recs.append(
                dict(
                    config=cfg_idx,
                    scenario=scenario,
                    n=n,
                    dataset=dataset,
                    method=m_name,
                    entry=entry,
                    J=known[entry],
                    is_null=known[entry] == 0,
                    p_value=float(pvals[m_idx, entry]),
                    holm_reject=int(decs[entry]),
                    all_ties=int(tie_row[entry]),
                )
            )
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--replacements", type=int, default=79)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mcnemar_df = analyze_archived_mcnemar(out_dir)
    print("=== E5 McNemar Adjusted ===")
    print(mcnemar_df.to_string(index=False))

    n_reps = 20 if args.smoke else args.replicates
    tasks = [(c, d, SEED_ROOT, args.replacements) for c in (0, 1) for d in range(n_reps)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rows in enumerate(pool.map(eval_tie_dataset, tasks)):
            records.extend(rows)

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "tie_decisions.csv.gz", index=False, compression="gzip")

    summary_rows = []
    for (cfg, method), sub in df.groupby(["config", "method"]):
        n_ds = sub["dataset"].nunique()
        fwer = float(sub[sub["is_null"]].groupby("dataset")["holm_reject"].max().mean())
        rej = sub.groupby("entry")["holm_reject"].mean()
        null_all_ties = float(sub[sub["is_null"]]["all_ties"].mean())
        entry0_all_ties = float(sub[sub["entry"] == 0]["all_ties"].mean())
        summary_rows.append(
            dict(
                config=cfg,
                scenario=sub["scenario"].iloc[0],
                n=int(sub["n"].iloc[0]),
                method=method,
                datasets=n_ds,
                fwer=fwer,
                power_entry0=float(rej.get(0, np.nan)),
                power_entry2=float(rej.get(2, np.nan)),
                null_all_ties_rate=null_all_ties,
                entry0_all_ties_rate=entry0_all_ties,
            )
        )
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "tie_summary.csv", index=False)
    print("\n=== Tie-Breaking Sensitivity (N=256) ===")
    print(sum_df.to_string(index=False))

    manifest = {
        "seed_root": SEED_ROOT,
        "replicates": n_reps,
        "K": args.replacements,
        "seconds": time.perf_counter() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
