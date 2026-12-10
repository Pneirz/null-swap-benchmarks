"""Compute contextual Bayes Brier gains by exact enumeration."""
import argparse
import csv
from pathlib import Path

from binary_controls import KEYS, exact_truth


def profiles():
    designs = ('xor_independent', 'xor_noisy_copy', 'xor_exact_feature', 'exact_response_copy')
    gains = {design: dict(zip(KEYS, (gain for gain, _ in exact_truth(design)))) for design in designs}
    for design, target, full in (
        ('xor_independent', 0, (1,)),
        ('xor_noisy_copy', 0, (1, 2)),
        ('xor_noisy_copy', 2, (0, 1)),
        ('xor_exact_feature', 0, (1, 2)),
        ('xor_exact_feature', 2, (0, 1)),
        ('exact_response_copy', 2, (0, 1)),
    ):
        yield design, 'ABZ'[target], *(float(gains[design][target, context]) for context in ((), (1,), full))
    # V is independent of the joint law of A, B, Z and Y.
    yield 'independent_bit', 'V', 0.0, 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['design', 'target', 'empty_context', 'given_B', 'full_context'])
        writer.writerows(profiles())


if __name__ == '__main__':
    main()
