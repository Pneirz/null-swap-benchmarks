# Protocol: Single-Split Asymptotic Power Theorem and Verification

- **Version:** v1 (2026-12-10)
- **Script:** `experiments/v4/exp_power_single_split.py`
- **Root evaluation seed:** `202612101`
- **Output directory:** `experiments/v4/runs/power_single_split/`

## Setup
- Linear Gaussian model: $X_i = (X_{i,S}, X_{i,j}) \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, $d = |S| + 1$, $Y_i = X_{i,S}^\top \beta_S + b_N X_{i,j} + \epsilon_i$, $\epsilon_i \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$, $b_N = \sqrt{\eta / N}$.
- Single train/test split: $n_{\rm tr} = \lfloor \rho N \rfloor$, $n_{\rm te} = N - n_{\rm tr}$, $r = (1 - \rho) / \rho$.
- Fit: zero-intercept ordinary least squares on training rows, evaluated by mean squared error on test rows.
- Replacement schemes:
  1. `gaussian_draw`: i.i.d. $N(0, 1)$ conditional replacement columns across train and test.
  2. `row_perm`: independent uniform row permutations of $X_j$ across all $N$ rows.

## Prespecified computations
1. Exact numerical evaluation of $F_{T,{\rm null}}(t)$ and $\mathrm{Pow}^{\rm split}_{K,m,\rho}(\eta)$, cross-checked against $2{,}000{,}000$ Monte Carlo draws of $(W_{\rm tr}, W_{\rm te})$ (tolerance $< 10^{-3}$).
2. Signal thresholds $\eta_{80}$ and $\eta_{90}$ at $\alpha = 0.05$ for $\rho \in \{0.5, 0.7, 0.8\}$ and $(K, m) \in \{(19, 1), (39, 2), (79, 4), (99, 5), (999, 50)\}$, plus optimal split fraction scan $\rho \in \{0.50, 0.55, \dots, 0.90\}$ at $(K, m) = (19, 1)$.
3. Finite-sample simulation ($4{,}000$ datasets per cell) across $N \in \{100, 400, 1600\}$, $|S| \in \{1, 10\}$, $\rho \in \{0.5, 0.8\}$, $K = 19$ ($m = 1$), $\eta \in \{0, 4, 8, 12, 16\}$, for both `gaussian_draw` and `row_perm`, recording empirical rank-test rejection rate and uncalibrated single-split LOCO ($\widehat G > 0$) rejection rate against the theoretical limits.
