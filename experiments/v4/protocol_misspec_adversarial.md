# Protocol: Adversarial Confounder-Misspecification Under Zero Bayes Gain

- **Version:** v1 (2026-12-10)
- **Script:** `experiments/v4/exp_misspec_adversarial.py`
- **Root evaluation seed:** `202612107`

## Design ($Y \perp X_j \mid W$, so $J[\{W\}, X_j] = 0$ in all configurations)
- Sample size: $N = 512$ (256 train / 256 test) per replicate; $2{,}000$ disjoint unlabeled rows for $Q_j$ estimation; $K = 79$ draws; $\alpha = 0.05$; $1{,}000$ independent datasets per configuration.
- **Linear confounding** ($\sigma_X \in \{0.5, 1.0\}$, $\beta \in \{0.5, 1.0, 2.0\}$):
  $W \sim N(0,1)$, $X_j = W + \sigma_X \epsilon_X$, $Y \mid W \sim \mathrm{Bernoulli}(\mathrm{expit}(\beta W))$; learner = L2 logistic regression ($\lambda = 1$) on $(W, X_j)$.
- **Nonlinear confounding** ($\beta_{\rm nl} = 1.5$):
  $W \sim N(0,1)$, $X_j = (W^2 - 1)/\sqrt{2} + 0.5\epsilon_X$, $Y \mid W \sim \mathrm{Bernoulli}(\mathrm{expit}(1.5 (W^2 - 1)/\sqrt{2}))$; learner = degree-2 L2 logistic regression on $(W, X_j)$.
- **Samplers $Q_j$:**
  1. `oracle`: exact $P(X_j \mid W)$.
  2. `est_well`: OLS on the 2,000 unlabeled rows using the true basis ($W$ for linear; $(W, W^2)$ for nonlinear) + residual standard deviation.
  3. `misspec`: omits confounder $W$ (marginal Gaussian) in the linear configurations, or omits $W^2$ (linear Gaussian in $W$ only) in the nonlinear configuration.

Report empirical Type I error ($\alpha = 0.05$) for both `CRT_refit` and `HRT`, mean per-row $\mathrm{KL}(P \| Q)$, and mean per-row $\mathrm{TV}(P, Q)$ (exact 1D Gaussian TV).
