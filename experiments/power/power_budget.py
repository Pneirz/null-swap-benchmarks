"""Recompute the Gaussian signal budget at level 0.05."""
import argparse
import csv
from pathlib import Path

from scipy.optimize import brentq
from scipy.stats import norm

from theory import power_ftest_chi2, power_rank_chi2


def budget():
    standard = [float((norm.ppf(0.95) + norm.ppf(power)) ** 2) for power in (0.8, 0.9)]
    yield 'ceiling_sign_known', '', '', *standard, 1.0
    powers = [brentq(lambda eta: power_ftest_chi2(eta) - power, 1e-6, 100) for power in (0.8, 0.9)]
    yield 'two_sided', '', '', *powers, powers[0] / standard[0]
    for k, m in ((999, 50), (99, 5), (39, 2), (19, 1)):
        powers = [brentq(lambda eta: power_rank_chi2(eta, k, m) - power, 1e-6, 100)
                  for power in (0.8, 0.9)]
        yield 'rank', k, m, *powers, powers[0] / standard[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['test', 'K', 'm', 'eta80', 'eta90', 'ratio80'])
        writer.writerows(budget())


if __name__ == '__main__':
    main()
