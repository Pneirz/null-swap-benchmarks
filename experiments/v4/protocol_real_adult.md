# Protocol: Real-Data Case Study on UCI Adult Census Income

- **Version:** v1 (2026-12-10)
- **Script:** `experiments/v4/exp_real_adult.py`
- **Data source:** `experiments/v4/data/adult.csv.gz` (45,222 complete rows, 14 features, binary `income > 50K`).
- **Root evaluation seed:** `202612106`

## Disjoint Partition (Without Replacement)
- `N_unlab = 20,000` rows (outcome `target` dropped): split `16,000` train / `4,000` calibration+eval to fit conditional samplers $Q_j(\cdot \mid X_S)$ and verify out-of-sample $Q_j$ quality.
- `N_primary = 2,000` disjoint rows: `500` (25%) learner-selection split (5-fold CV Brier across `l1_logistic`, `rf300`, `hgbc`), `750` train, `750` test.
- `N_small = 512` disjoint rows (fixed sparse `l1_logistic` with `C=0.25`, 256 train / 256 test) to examine sparse HRT tie-breaking on real data.

## Prespecified Contextual Family ($L = 8$, $K = 199$ draws, Holm $\alpha = 0.05$)
Four real targets, each evaluated in a **Reduced** context and the **Full** 13-feature context:
1. `education-num` (integer 1..16; `HistGradientBoostingClassifier` multiclass sampler):
   - Reduced (10 features, omitting `education`, `relationship`, `fnlwgt`) vs. Full (13 features, including exact 1-to-1 partner `education`).
2. `relationship` (6 categories; `HistGradientBoostingClassifier` multiclass sampler):
   - Reduced (10 features, omitting `marital-status`, `education`, `fnlwgt`) vs. Full (13 features, including `marital-status`).
3. `capital-gain` (continuous zero-inflated; two-part hurdle HGB classifier + log-scale HGB regressor with 4,000-row calibration residuals):
   - Reduced (7 demographic/family features) vs. Full (13 features).
4. `fnlwgt` (continuous census weight; HGB mean + log-variance heteroscedastic sampler with 4,000-row calibration standardized residuals):
   - Reduced (4 minimal demographic features: `age, sex, race, native-country`) vs. Full (13 features).

## Methods Compared
On identical splits and identical $K = 199$ draws: `LOCO (z-test)`, `Marginal Shuffle (rank)`, `HRT (1 fit)`, `CRT Refit (200 fits)`, recording p-values, Holm rejections, point contrasts, chosen learner, and exact wall-clock runtime per method.
