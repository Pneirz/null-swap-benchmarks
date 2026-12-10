"""Regenerate Gaussian, XOR and exact-response-copy control summaries."""
import argparse
from pathlib import Path

import pandas as pd


KEYS = ['case', 'learner', 'target', 'context', 'order']
METRICS = ['mse_original', 'mse_null', 'mse_context', 'delta_mse', 'G_mse', 'J_brier']


def summarize(inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(inputs / 'gaussian/summary.csv')
    metrics = ['risk_original', 'risk_null', 'risk_context', 'delta', 'G']
    risks = data.pivot(index=['case', 'J'], columns='metric', values='mean')[metrics]
    cases = pd.read_csv(inputs / 'gaussian/analytic_reference.csv', usecols=['case', 'n', 'd', 'b'])
    cases.merge(risks.reset_index(), on='case', validate='one_to_one').to_csv(output / 'gaussian.csv', index=False)

    fixed = pd.read_csv(inputs / 'fixed_xor/records.csv', keep_default_na=False)
    fixed = fixed.groupby(KEYS, as_index=False)[METRICS].mean()
    outer_path = inputs / 'outer_xor/dataset_means.csv.gz'
    if outer_path.exists():
        outer = pd.read_csv(outer_path, keep_default_na=False)
    else:
        records = pd.read_csv(inputs / 'outer_xor/records.csv', keep_default_na=False)
        outer = records.groupby(['dataset', *KEYS], as_index=False)[METRICS].mean()
    outer = outer.groupby(KEYS, as_index=False)[['delta_mse', 'G_mse']].mean()
    joined = fixed.merge(outer, on=KEYS, suffixes=('', '_outer'), validate='one_to_one')
    entries = {(0, '1'), (0, '1;2'), (1, '0'), (1, '0;2')}
    selected = joined[['target', 'context']].apply(tuple, axis=1).isin(entries)
    joined.loc[selected & joined.learner.eq('rf_sqrt')].to_csv(output / 'xor_attenuation.csv', index=False)

    copied = pd.read_csv(inputs / 'response_copy/records.csv', keep_default_na=False)
    copied = copied.loc[copied.case.eq('xor_exact_copy') & copied.order.eq(3)]
    copied.groupby(KEYS, as_index=False)[METRICS].mean().to_csv(output / 'response_copy.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, help='run directory or archived reference directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.inputs, args.output)


if __name__ == '__main__':
    main()
