# Protocol: Continuous-Target Benchmark with Nonlinear Heteroscedastic Law

- **Version:** v1 (2026-12-10, pre-dev learner check)
- **Script:** `experiments/v4/exp_continuous_target.py`
- **Data source:** `experiments/v4/data/credit_default.csv.gz` (30,000 rows, 23 numeric covariates; label dropped).
- **Dev seed:** `17` (30 datasets to verify learner choice and runtime before full run).
- **Root evaluation seed:** `202612103`

## Data-generating process and disjoint sampling
- Standardized covariates: $u_1 = (W_0 - \bar W_0)/\mathrm{sd}(W_0)$ (`x1`), $u_2 = (W_{11} - \bar W_{11})/\mathrm{sd}(W_{11})$ (`x12`).
- Disjoint sampling without replacement per replicate: $5{,}000$ unlabeled rows for $Q_j$ estimation + $512$ labeled evaluation rows (256 train / 256 test).
- Continuous target law:
  - $\mu(W) = 0.6 \sin(u_1) + 0.5 u_2$,
  - $s(W) = 0.5 + 0.35\,\mathrm{expit}(u_1 - u_2)$,
  - $X_{\rm cont} = \mu(W) + s(W)\,\xi$, $\xi \sim N(0, 1)$,
  - $Z_{\rm cont} = 0.8 X_{\rm cont} + 0.6 \zeta$, $\zeta \sim N(0, 1)$ independent,
  - $V_{\rm cont} \sim N(0, 1)$ independent, $B \sim \mathrm{Bernoulli}(1/2)$ independent.
- Binary response $Y \in \{0, 1\}$:
  - `block_null`: $P(Y=1\mid W, \dots) = \mathrm{expit}(0.4 u_1 - 0.3 u_2)$.
  - `interaction`: $P(Y=1\mid W, X_{\rm cont}, B, \dots) = \mathrm{expit}(0.4 u_1 - 0.3 u_2 + 0.9(2B-1)(X_{\rm cont} - \mu(W))/s(W))$.

## Contextual family, learner, and samplers
- $L = 4$ entries, all conditioning on $W_{23}$: (0) $X_{\rm cont}\mid\{W,B\}$, (1) $Z_{\rm cont}\mid\{W,X_{\rm cont},B\}$, (2) $X_{\rm cont}\mid\{W,B,Z_{\rm cont}\}$, (3) $V_{\rm cont}\mid\{W,X_{\rm cont},B,Z_{\rm cont}\}$.
- Frozen learner (confirmed on dev seed 17 with 30/30 Entry 0 power and 28/30 Entry 2 power): pairwise L1 logistic regression (`C=0.1`, `liblinear`, `random_state=0`, degree-2 polynomial expansion via `PairwiseContextCache`).
- Methods compared on shared splits and identical $K=79$ draws: `conditional_refit_rank`, `hrt_rank`, `loco_holdout_z`.
- Replicates: $500$ per configuration ($3{,}000$ datasets total).
- Samplers $Q_j$ on the 5,000 disjoint unlabeled rows:
  - `oracle`: exact conditional Gaussian $P(X_j \mid X_S)$.
  - `hgbr_hetero`: 4,000/1,000 split of the 5,000 unlabeled rows; `HistGradientBoostingRegressor` for $\hat\mu(X_S)$ and for $\log(\hat r^2 + 10^{-4})$ giving $\hat s(X_S)$, sampling $\tilde X_j = \hat\mu(X_S) + \hat s(X_S) e^*$ with $e^*$ drawn with replacement from standardized 1,000-row calibration residuals.
  - `linear_homo`: Ridge regression ($\alpha=1.0$) for $\hat\mu(X_S)$ + constant residual SD $\hat\sigma$ Gaussian draws.
