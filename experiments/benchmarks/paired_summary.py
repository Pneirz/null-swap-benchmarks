"""Analyze paired E5 decisions and exact binomial bounds.

Per part: family-wise error on zero-gain entries and power at entry 0 for each method, with exact
one-sided binomial bounds at alpha = 0.05 / (number of bounds in the part). Per configuration with
signal: paired power difference (refit minus HRT) at entry 0, exact McNemar test, and the hybrid
score interval of Newcombe (1998) with his adjustment of the phi coefficient.

"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

Z95 = 1.959964


def upper(k, n, a):
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))


def lower(k, n, a):
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def wilson(k, n, z=Z95):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(n11, n10, n01, n00):
    """Difference p(refit) - p(HRT); n10 = refit only, n01 = HRT only."""
    n = n11 + n10 + n01 + n00
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n)
    l2, u2 = wilson(n11 + n01, n)
    a = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    b = n11 * n00 - n10 * n01
    c = b - n / 2 if b > n / 2 else (0.0 if b >= 0 else b)
    phi = 0.0 if a == 0 else c / np.sqrt(a)
    lo = p1 - p2 - np.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = p1 - p2 + np.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return p1 - p2, lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='parent of e5_a, e5_b and e5_c')
    args = parser.parse_args()
    for part in "abc":
        folder = args.root / f'e5_{part}'
        path = folder / 'decisions.csv'
        if not path.exists():
            path = folder / 'decisions.csv.gz'
        data = pd.read_csv(path)
        configs = sorted(data.config.unique())
        bounds = sum(2 * (1 + (c != 0)) for c in configs)
        alpha = 0.05 / bounds
        print(f"\n=== part {part}: {bounds} bounds, alpha per bound {alpha:.4f}")
        for config in configs:
            sub = data[data.config == config]
            datasets = sub.dataset.nunique()
            label = f"config {config} {sub.scenario.iloc[0]} N={sub.n.iloc[0]}"
            for method in ("refit_rank", "hrt_rank"):
                rows = sub[sub.method == method]
                errors = int(rows[rows.is_null].groupby("dataset").holm_reject.max().sum())
                line = f"{label} {method}: error {errors}/{datasets} upper {upper(errors, datasets, alpha):.4f}"
                if config != 0:
                    hits = int(rows[rows.entry == 0].holm_reject.sum())
                    line += f"; power {hits}/{datasets} lower {lower(hits, datasets, alpha):.4f}"
                print(line)
            if config != 0:
                first = sub[sub.entry == 0]
                r = first[first.method == "refit_rank"].set_index("dataset").holm_reject
                h = first[first.method == "hrt_rank"].set_index("dataset").holm_reject.reindex(r.index)
                n11 = int(((r == 1) & (h == 1)).sum())
                n10 = int(((r == 1) & (h == 0)).sum())
                n01 = int(((r == 0) & (h == 1)).sum())
                n00 = int(((r == 0) & (h == 0)).sum())
                diff, lo, hi = newcombe_paired(n11, n10, n01, n00)
                p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                verdict = "refit wins" if lo > 0 else ("HRT wins" if hi < 0 else "no difference detected")
                print(f"  paired entry 0: both {n11}, refit only {n10}, HRT only {n01}, neither {n00}; "
                      f"difference {diff:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}], exact McNemar p {p:.3g} -> {verdict}")
        # Descriptive, not in the protocol: share of zero-gain entries with p = 1, the value the rank
        # p-value takes when no draw raises the test error (for example, all K errors tie with the original).
        null_rows = data[data.is_null]
        shares = null_rows.assign(p_one=null_rows.p_value >= 1 - 1e-12).groupby(["config", "method"]).p_one.mean()
        print("  descriptive, zero-gain entries with p = 1: " + "; ".join(
            f"config {c} {m} {v:.3f}" for (c, m), v in shares.items()))


if __name__ == "__main__":
    main()
