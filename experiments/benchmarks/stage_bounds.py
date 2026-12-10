"""Recompute exact one-sided binomial bounds for E2, E3 and E4."""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import beta


STAGES = {
    'e2': ('familywise_error', 3),
    'e2c': ('familywise_error', 3),
    'e3': ('familywise_error_nulls', 5),
    'e3b': ('familywise_error_nulls', 5),
    'e4': ('familywise_error', 2),
    'e4b': ('familywise_error', 2),
}


def lower(count, n, alpha):
    return float(beta.ppf(alpha, count, n - count + 1)) if count else 0.0


def upper(count, n, alpha):
    return float(beta.ppf(1 - alpha, count + 1, n - count)) if count < n else 1.0


def stage_bounds(directory):
    for stage, (column, tests) in STAGES.items():
        path = directory / stage / 'summary.csv'
        if not path.is_file():
            continue
        for row in pd.read_csv(path).to_dict('records'):
            n = row['datasets']
            alpha = 0.05 / tests
            errors = round(row[column] * n)
            hits = round(row['reject_entry0'] * n) if row.get('config', 0) else None
            yield {'stage': stage, 'config': row.get('config'), 'n': row.get('n'), 'method': row['method'],
                   'datasets': n, 'alpha_per_bound': alpha, 'false_datasets': errors, 'fwer': errors / n,
                   'fwer_lower': lower(errors, n, alpha), 'fwer_upper': upper(errors, n, alpha),
                   'primary_hits': hits, 'primary_power': hits / n if hits is not None else None,
                   'primary_lower': lower(hits, n, alpha) if hits is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = list(stage_bounds(args.inputs))
    if not rows:
        parser.error('no E2, E3 or E4 summaries found')
    pd.DataFrame(rows).convert_dtypes().to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
