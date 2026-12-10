# Protocol: Stage E2-Disjoint Without Replacement on UCI Credit Default

- **Version:** v1 (2026-12-10)
- **Script:** `experiments/v4/exp_e2_disjoint.py`
- **Data source:** `experiments/v4/data/credit_default.csv.gz` (30,000 rows, 23 numeric covariates `x1..x23`; clinical/outcome label dropped).
- **Root evaluation seed:** `202612102`

## Data-generating process and disjoint sampling
- Standardized covariate score: $u(W) = (W_{\mathrm{std},0} + W_{\mathrm{std},11}) / 2$, using `x1` (credit limit `LIMIT_BAL`, col 0) and `x12` (first bill statement `BILL_AMT1`, col 11).
- In each replicate $d \in \{0, \dots, 1999\}$:
  - Draw $5{,}512$ row indices **without replacement** from $\{0, \dots, 29{,}999\}$.
  - First $5{,}000$ rows form the unlabeled $Q_j$ training set (no $Y$).
  - Remaining $512$ rows form the disjoint evaluation sample (split 256/256 into training and test).
- Target and context bits: $P(A=1\mid W) = \mathrm{expit}(0.8\,u(W))$, $B, V \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(1/2)$, $Z = A \oplus E$ with $E \sim \mathrm{Bernoulli}(0.2)$.
- Response:
  - `block_null`: $P(Y=1\mid W, A, B, Z, V) = 0.5 + 0.1(2\cdot\mathbf{1}[W_{11} > \mathrm{median}(W_{11})] - 1)$.
  - `xor_noisy`: adds $+0.2(2(A \oplus B) - 1)$.

## Prespecified contextual family and learner
- $L = 4$ entries, all conditioning on $W_{23}$: (0) $A\mid\{W,B\}$, (1) $Z\mid\{W,A,B\}$, (2) $A\mid\{W,B,Z\}$, (3) $V\mid\{W,A,B,Z\}$.
- Learner: L1-penalized logistic regression (`C=0.1`, `liblinear`, `random_state=0`, `max_iter=2000`, `tol=1e-6`) on standardized inputs + degree-2 polynomial terms (`StandardScaler` fitted on training fold only), computed via `PairwiseContextCache` (max pred diff $<10^{-14}$ vs. `PolynomialFeatures`).
- Methods compared on identical splits and $K=79$ conditional draws: `conditional_refit_rank`, `hrt_rank`, `loco_holdout_z`, `cpi_sampler_holdout_z`.
- Conditional samplers $Q_j$ fitted on the 5,000 disjoint unlabeled rows:
  - `well`: logistic regression using context bits plus standardized `x1` and `x12`.
  - `misspec`: logistic regression using context bits plus standardized `x12` only (omitting `x1`).

## Registered evaluation criteria
- Configurations (1,200 replicates each, 3,600 datasets total, $K = 79$ draws, Holm adjustment at $\alpha = 0.05$ over $L = 4$):
  1. `block_null`, `well`
  2. `xor_noisy`, `well`
  3. `xor_noisy`, `misspec`
- Simultaneous one-sided exact binomial bounds ($\alpha_{\rm bound} = 0.05 / 5 = 0.01$): FWER upper bound $\le 0.07$, Entry 0 power lower bound $\ge 0.80$.
