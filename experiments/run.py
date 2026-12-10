"""Run the benchmark configurations with their fixed seeds and budgets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Each tuple holds the script, replicate budget and fixed command-line settings.
BENCHMARKS = {
    'binary': ('binary_controls', 2000, '--seed 90471231'),
    'forest': ('benchmark', 400, '--seed 67722801 --trees 32'),
    'pairwise_unseeded': ('benchmark_pairwise', 400, '--penalty l1:0.1 --unseeded-solver'),
    'pairwise': ('benchmark_pairwise', 400, '--penalty l1:0.1'),
    'e1': ('benchmark_e1', 2000, '--seed 20261124 --penalty l1:0.1'),
    'e2': ('benchmark_e2', 2000, '--seed 20261125 --configs 0,1 --kind well'),
    'e2_misspecified_pilot': ('benchmark_e2', 400, '--seed 20261125 --configs 1 --kind misspec'),
    'e2_boost': ('benchmark_e2', 400, '--seed 20261125 --configs 1 --kind boost'),
    'e2_oracle': ('benchmark_e2', 400, '--seed 20261125 --configs 1 --kind oracle'),
    'e2_same_sample': ('benchmark_e2', 400, '--seed 20261125 --configs 1 --kind well --source same'),
    'e2_copies': ('benchmark_e2', 400, '--seed 20261125 --configs 2,3 --kind well'),
    'e2c': ('benchmark_e2', 2000, '--seed 20261130 --configs 1 --kind misspec'),
    'e3': ('benchmark_e3', 400, '--seed 20261127'),
    'e3b': ('benchmark_e3', 2000, '--seed 20261128'),
    'e4': ('benchmark_e4', 2000, '--seed 20261126'),
    'e4b': ('benchmark_e4', 2000, '--seed 20261129'),
    'e5_a': ('benchmark_e5', 2000, '--part a --seed 20261201'),
    'e5_b': ('benchmark_e5', 2000, '--part b --seed 20261202'),
    'e5_c': ('benchmark_e5', 2000, '--part c --seed 20261203'),
}


def launch(script, *args):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [sys.executable, str(HERE / f'{script}.py'), *map(str, args)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def run_benchmark(name, output, workers, smoke):
    script, replicates, settings = BENCHMARKS[name]
    flags = ['--replicates', 2 if smoke else replicates, '--workers', workers]
    if name != 'binary':
        flags.extend(['--replacements', 3 if smoke else 79])
    launch(f'benchmarks/{script}', *settings.split(), *flags, '--output', output / name)


def run_controls(output, smoke):
    gaussian_flags = ['--datasets', 2, '--null-repeats', 2] if smoke else []
    outer_flags = ['--datasets', 2] if smoke else []
    launch('controls/exp23_finite_control', '--suite', 'gaussian', *gaussian_flags,
           '--output-dir', output / 'gaussian')
    launch('controls/exp28_fixed_xor_order2', '--output-dir', output / 'fixed_xor_order2')
    launch('controls/exp29_fixed_xor_order3', '--reference-dir', output / 'fixed_xor_order2',
           '--output-dir', output / 'fixed_xor')
    launch('controls/exp30_outer_dgp_xor_order3', *outer_flags, '--output-dir', output / 'outer_xor')
    launch('controls/exp31_fixed_global_null_and_copy', '--output-dir', output / 'response_copy')
    launch('controls/summarize', output, '--output', output / 'control_summaries')


def main():
    groups = ('profiles', 'controls', 'power', 'power_simulations', 'forest_diagnostics',
              'stage_bounds', 'e5', 'all')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='+', choices=(*groups, *BENCHMARKS))
    parser.add_argument('--output', type=Path, help='run directory inside the checkout')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='use small budgets to check execution')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    output = (args.output or HERE / 'runs' / ('smoke' if args.smoke else 'full')).resolve()
    if not output.is_relative_to(ROOT):
        parser.error('--output must be inside the checkout')
    output.mkdir(parents=True, exist_ok=True)
    stages = ('profiles', 'controls', 'power', 'power_simulations', *BENCHMARKS, 'forest_diagnostics',
              'stage_bounds', 'e5_summary') if 'all' in args.stages else args.stages
    for stage in stages:
        if stage in BENCHMARKS:
            run_benchmark(stage, output, args.workers, args.smoke)
        elif stage == 'profiles':
            launch('benchmarks/profiles', '--output', output / 'bayes_profiles.csv')
        elif stage == 'controls':
            run_controls(output, args.smoke)
        elif stage == 'power':
            launch('power/power_budget', '--output', output / 'power_budget.csv')
        elif stage == 'power_simulations':
            launch('power/sim_power', '--workers', args.workers, '--out', output / stage,
                   '--M', 2 if args.smoke else 4000, '--studies', 2 if args.smoke else 2000)
            launch('power/sim_dimensionality', '--out', output / stage / 'dimensionality.csv',
                   '--replicates', 20 if args.smoke else 4000)
        elif stage == 'forest_diagnostics':
            decisions = output / 'forest/decisions.csv'
            if not decisions.exists() or args.smoke:
                decisions = HERE / 'reference/forest_diagnostics/baseline_risks.csv'
            launch('benchmarks/forest_diagnostics', '--decisions', decisions,
                   '--datasets', 2 if args.smoke else 100, '--output', output / stage)
        elif stage == 'stage_bounds':
            launch('benchmarks/stage_bounds', output, '--output', output / 'stage_bounds.csv')
        elif stage in ('e5', 'e5_summary'):
            if stage == 'e5':
                for part in ('e5_a', 'e5_b', 'e5_c'):
                    run_benchmark(part, output, args.workers, args.smoke)
            launch('benchmarks/paired_summary', output)


if __name__ == '__main__':
    main()
