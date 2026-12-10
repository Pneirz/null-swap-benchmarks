# Protocol: dCRT vs. HRT vs. Conditional Refit CRT Comparison

- **Version:** v1 (2026-12-10)
- **Script:** `experiments/v4/exp_dcrt_comparison.py`
- **Root evaluation seed:** `202612105`

## Design
Paired comparison on identical WDBC-based semisynthetic datasets (known conditional law $Q_j$ from `benchmark_e2.py` / `benchmark_e3.py`, $K = 79$ draws, Holm $\alpha = 0.05$ over $L = 4$ entries):
- **Pairwise L1 learner settings:** `block_null` ($N = 512$), `xor` ($N = 256$), `xor` ($N = 512$), computed via `PairwiseContextCache`.
- **Boosted tree (`HistGradientBoostingClassifier`, `max_iter=30, max_depth=4`) settings:** `block_null` ($N = 512$), `threshold` ($N = 256$), `threshold` ($N = 512$).

## Methods (identical $K=79$ conditional draws per dataset & entry)
1. `CRT_refit`: 80 full fits of the designated learner per entry.
2. `HRT`: 1 full fit of the designated learner per entry, scored on test rows across all $K$ draws.
3. `d0_CRT` (Liu et al., 2022, Section 2.2): distill $Y$ on $X_S$ once using the matching reduced learner (`pairs_l1` on $X_S$ for XOR settings; `HistGradientBoostingClassifier(max_iter=30, max_depth=4)` on $X_S$ for Threshold settings), form test residuals $r_Y = Y_{\rm test} - \hat m_S(X_{S,\rm test})$ and $r_X = X_{j,\rm test} - E_{Q_j}[X_j\mid X_{S,\rm test}]$, and rank $|r_X^\top r_Y|$ across the $K$ draws (0 refits).
4. `dI_CRT` (`d_scalar-CRT`, four-parameter scalar distillation): using the same reduced distillation $\hat m_S(X_S)$ fitted on training rows, fit on each candidate draw a 4-parameter logistic regression of $Y_{\rm train}$ on $(X_j, \hat m_S(X_S), X_j \cdot \hat m_S(X_S))$ and rank held-out test Brier risk across the $K$ draws. Note: this scalar-distillation variant omits the $k\approx\lceil 2\log p\rceil$ context-variable screening rule of the original d$_I$-CRT of Liu et al. (2022).
5. `d_pair_CRT` (target-context interaction dCRT): using $\hat m_S(X_S)$ fitted on training rows, fit on each candidate draw an L1-penalized logistic regression (`C=0.1`) of $Y_{\rm train}$ on standardized $(\hat m_S(X_S), X_j, X_j \cdot X_{S,\rm std})$ ($O(p)$ parameters instead of $O(p^2)$) and rank held-out test Brier risk across the $K$ draws.

For every method and setting ($300$ replicates per configuration across all 6 configurations, $1{,}800$ datasets total), record FWER, Entry 0 primary power, Entry 2 partial-redundancy power, and per-dataset wall-clock compute time in milliseconds.
