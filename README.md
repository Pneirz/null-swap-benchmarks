# null-swap-benchmarks

Reproducible benchmark suite, frozen evaluation protocols, and archived CSV/JSON reference summaries for conditional randomization, holdout randomization, leave-one-covariate-out, and null-swap feature-importance contrasts.

## Environment Setup

Use Python 3.12.10 and run all commands from the repository root:

```sh
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell), then install the package and pinned experiment dependencies:

```sh
python -m pip install -r experiments/requirements.txt -e .
```

## Quick Verification (No Model Fitting)

Rebuild archived control summaries, stage bounds, paired decision checks, pairwise polynomial checks, and unit tests:

```sh
python experiments/controls/summarize.py experiments/reference --output /tmp/verify_controls
python experiments/benchmarks/stage_bounds.py experiments/reference --output /tmp/verify_controls/stage_bounds.csv
python experiments/benchmarks/paired_summary.py experiments/reference
python experiments/v4/fast_pairwise.py --check
python -m pytest tests/
```

## Smoke Run

Exercise the primary benchmark driver in `--smoke` mode (2 datasets per configuration, 3 replacement draws for semisynthetic rank tests, 479 draws for binary controls):

```sh
python experiments/run.py profiles power binary e1 e5 --smoke --workers 2
```

Drop `--smoke` to execute full replicate budgets. Full runs write under `experiments/runs/` or `experiments/v4/runs/` (both ignored by Git) and can take several hours on 16 workers.

## Staged Benchmark Register

### Driver Benchmarks (`experiments/run.py`) and Controls

| Run | Stage / Script | Configuration and Budget | Root Seed | Archived Path |
| --- | --- | --- | --- | --- |
| 1 | `binary` (`experiments/benchmarks/binary_controls.py`) | Exact conditional/marginal ranks, 12 entries, 479 draws, 2,000 datasets/setting | `90471231` | `experiments/reference/binary/` |
| 2 | `forest` (`experiments/benchmarks/benchmark.py`) | Semisynthetic 32-tree subsampled forest, 400 datasets/setting | `67722801` | `experiments/reference/forest/` |
| 3 | `pairwise_unseeded` (`experiments/benchmarks/benchmark_pairwise.py`) | Pairwise L1 logistic, uncontrolled solver seed, 400 datasets/setting | `20261123` | `experiments/reference/pairwise_unseeded/` |
| 4 | `pairwise` (`experiments/benchmarks/benchmark_pairwise.py`) | Pairwise L1 logistic with `liblinear` seeded at 0, 400 datasets/setting | `20261123` | `experiments/reference/pairwise/` |
| 5 | `e1` (`experiments/benchmarks/benchmark_e1.py`) | Known conditional law with pairwise L1 logistic, 2,000 datasets/setting | `20261124` | `experiments/reference/e1/` |
| 6 | `e2` (`experiments/benchmarks/benchmark_e2.py`) | Disjoint-unlabeled conditional sampler (5,000 rows), 2,000 datasets/setting | `20261125` | `experiments/reference/e2/` |
| 7 | `e2_misspecified_pilot`, `e2_boost`, `e2_oracle`, `e2_same_sample`, `e2_copies`, `e2_copies` (2nd config) | Descriptive sampler and copy sensitivity controls, 400 datasets/setting | `20261125` | `experiments/reference/e2_*/` |
| 8 | `e4` (`experiments/benchmarks/benchmark_e4.py`) | L2 logistic CRT refit vs. normal-approximation CPI, log loss, 2,000 datasets/size | `20261126` | `experiments/reference/e4/` |
| 9 | `e3` (`experiments/benchmarks/benchmark_e3.py`) | CV-selected learner (25% split), 400 datasets/setting | `20261127` | `experiments/reference/e3/` |
| 10 | `e3b` (`experiments/benchmarks/benchmark_e3.py`) | CV-selected learner (25% split), 2,000 datasets/setting | `20261128` | `experiments/reference/e3b/` |
| 11 | `e4b` (`experiments/benchmarks/benchmark_e4.py`) | Replication of Stage E4 on fresh datasets, 2,000 datasets/size | `20261129` | `experiments/reference/e4b/` |
| 12 | `e2c` (`experiments/benchmarks/benchmark_e2.py`) | Misspecified conditional law (omitting one covariate), 2,000 XOR datasets | `20261130` | `experiments/reference/e2c/` |
| 13 | `e5` (`experiments/benchmarks/benchmark_e5.py`) | Paired CRT refit vs. 1-fit HRT across E1, E2, E3b (18,000 datasets total) | `20261201`--`20261203` | `experiments/reference/e5_a/`, `e5_b/`, `e5_c/` |

Additional driver stages in `experiments/run.py`:
- `profiles` (`experiments/benchmarks/profiles.py`): exact Bayes gains for binary contextual designs.
- `controls` (`experiments/controls/`): Gaussian OLS (`exp23_finite_control.py`, seed `2026090723`), fixed XOR orders 2 and 3 (`exp28_fixed_xor_order2.py`, `exp29_fixed_xor_order3.py`), 100 outer XOR datasets (`exp30_outer_dgp_xor_order3.py`, seed `2026090930`), and exact response-copy controls (`exp31_fixed_global_null_and_copy.py`, seed `2026090931`). Archived under `experiments/reference/gaussian/`, `fixed_xor/`, `outer_xor/`, `response_copy/`.
- `power` & `power_simulations` (`experiments/power/`): quadrature power thresholds, repeated-CV simulations (`power_simulations/study_a_datasets.csv.gz`, `study_b_cells.csv`), and dimensionality sweep (`dimensionality.csv`).
- `forest_diagnostics` (`experiments/benchmarks/forest_diagnostics.py`): baseline risk checks on the first 100 noisy-XOR datasets (`experiments/reference/forest_diagnostics/`).

### Extended Benchmarks (`experiments/v4/`)

| Run | Script & Protocol | Scope and Budget | Root Seed | Archived Path |
| --- | --- | --- | --- | --- |
| 14 | `experiments/v4/exp_power_single_split.py` (`protocol_power_single_split.md`) | Single-split OLS rank power limit and uncalibrated LOCO null rate, 4,000 replicates/cell | `202612101` | `experiments/v4/reference/power_single_split/` |
| 15 | `experiments/v4/exp_e2_disjoint.py` (`protocol_e2_disjoint.md`) | Stage E2-disjoint without replacement on Credit Default (`5,000` unlabeled + `512` eval), 1,200 replicates/config | `202612102` | `experiments/v4/reference/e2_disjoint/` |
| 16 | `experiments/v4/exp_continuous_target.py` (`protocol_continuous_target.md`) | Continuous target with oracle Gaussian, heteroscedastic HGBR, and Ridge samplers, 500 replicates/config | `202612103` | `experiments/v4/reference/continuous_target/` |
| 17 | `experiments/v4/exp_e5_formal_and_ties.py` | E5 multiplicity adjustment (Holm/BH) and N=256 randomized tie-breaking sensitivity, 2,000 replicates/config | `202612104` | `experiments/v4/reference/e5_formal/` |
| 18 | `experiments/v4/exp_dcrt_comparison.py` (`protocol_dcrt.md`) | Paired CRT refit, HRT, `d0_CRT`, scalar `dI_CRT` (`d_scalar-CRT`), and `d_pair_CRT`, 300 replicates/config | `202612105` | `experiments/v4/reference/dcrt_comparison/` |
| 19 | `experiments/v4/exp_real_adult.py` (`protocol_real_adult.md`) | UCI Adult census case study (`45,222` complete rows, `20,000` unlabeled, `K=199` draws) | `202612106` | `experiments/v4/reference/real_adult/` |
| 20 | `experiments/v4/exp_misspec_adversarial.py` (`protocol_misspec_adversarial.md`) | Adversarial confounder-misspecification control (linear and nonlinear `W^2`), 1,000 replicates/config | `202612107` | `experiments/v4/reference/misspec_adversarial/` |

In addition, `experiments/v4/reference/counterexamples/` archives the correlated-input Ridge bias sweep (`dependent_inputs_ridge_counterexample.csv`) and collapsed noisy-copy profile summary (`collapsed_summary.csv`).

### Nomenclature Note for Distilled CRT

In `experiments/v4/exp_dcrt_comparison.py`, the entry recorded as `dI_CRT` in `summary.csv` and `decisions.csv.gz` implements a four-parameter scalar distillation fit on `(X_j, m_hat_S, X_j * m_hat_S)` without context-variable screening. Because the original `d_I-CRT` of Liu et al. (2022) screens roughly `ceil(2 log p)` context covariates to form interactions, summary reporting labels this fixed four-parameter variant `d_scalar-CRT`, alongside `d_pair-CRT` which includes all `X_j * X_S` pairwise terms.

## Data Sources

- Synthetic Gaussian, binary, XOR, response-copy, and misspecification studies generate covariates and responses deterministically from fixed seeds.
- Semisynthetic WDBC benchmarks use the 569-row, 30-feature matrix from `sklearn.datasets.load_breast_cancer()` (Wolberg, Mangasarian, and Street; UCI Machine Learning Repository, [Breast Cancer Wisconsin (Diagnostic), CC BY 4.0](https://doi.org/10.24432/C5DW2B)).
- Extended benchmarks and real-data case studies use UCI Credit Default ([DOI: 10.24432/C55S3H](https://doi.org/10.24432/C55S3H)) and UCI Adult ([DOI: 10.24432/C5XW20](https://doi.org/10.24432/C5XW20)). Download both datasets from OpenML and verify SHA-256 digests against `experiments/v4/data/data_manifest.json` before re-running scripts 15, 16, or 19:

```sh
python experiments/v4/download_datasets.py
```

Scripts `exp_e2_disjoint.py`, `exp_continuous_target.py`, `exp_e5_formal_and_ties.py`, `exp_dcrt_comparison.py`, and `exp_real_adult.py` also accept `--smoke` for fast execution checks.
