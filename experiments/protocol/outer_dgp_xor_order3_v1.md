# Observed null-swap across independent XOR datasets, version 1

## Purpose

This study checks the observed training-column permutation under repeated data
generation. It does not replace the fixed-dataset study. The fixed study asks
how one saved dataset behaves under the declared split plan. This study asks how
the same procedure behaves across new draws from a stated XOR distribution.

## Cases and data

The study has two binary-response cases, `xor_noise` and `xor_signal`. For each
outer dataset `b=0,...,99`, draw 128 independent three-column rows uniformly on
`[-1,1]^3`, then draw independent outcome uniforms. Let

`Q = 2 * 1[X0 and X1 have different signs] - 1` and
`T = 2 * 1[X2 > 0] - 1`.

The response probability is `0.5 + 0.2 Q + c T`, with `c=0` for `xor_noise`
and `c=0.25` for `xor_signal`. The two cases use the same X rows and outcome
uniforms within an outer dataset. Outer datasets use distinct, fixed seeds.
The run saves every generated row and response.

For Brier loss, the known increment is `J=0.04` for an XOR member given its
partner, `J=c^2` for X2, and zero otherwise. This is a reference from the DGP;
it is not an estimate produced by the learner.

## Per-dataset procedure

Within every outer dataset, create exactly 20 distinct complete 60/40
train/test partitions: 76 train rows and 52 test rows. Rows do not repeat
within a partition. Partitions from different repeats may share rows.

For each repeat and target column, make one permutation of the 76 observed
training values. Share that target permutation across all contexts for that
target and repeat. Do not permute Y or any test column. Evaluate all twelve
target/context entries through order three with logistic regression, a 100-tree
standard random forest, and the predeclared `rf_pair` reference. The latter
recomputes its known XOR input after a target permutation; it is a reference for
representation, not an interaction-discovery claim.

Save all entries, arms, risks, Brier contrasts, split identities and permutation
identities. No sign, interval or model result can remove an entry.

## Primary uncertainty target

For entry `e`, let `d[b,r,e]` be its Brier null-swap contrast
`mse_null - mse_original`. Its dataset-level value is

`dbar[b,e] = mean_r d[b,r,e]` over the 20 declared repeats.

The 100 `dbar[b,e]` values are independent because their outer datasets are
independent. They, not the 20 overlapping splits, form the units for the
primary uncertainty calculation. The primary family contains all 72 declared
case/learner/target/context entries. Before looking at results, use two-sided
Bonferroni 95% t intervals for their mean across outer datasets:

`mean_b dbar[b,e] +/- t_(99, 1 - 0.05/(2*72)) * sd_b(dbar[b,e]) / sqrt(100)`.

This gives at least 95% simultaneous coverage for the 72 mean procedure
contrasts if the independent-dataset t approximation is adequate. The report
must state the count of known-zero entries whose intervals include zero and list
every exception. It must not require an observed all-zero result or alter the
family after seeing signs.

These intervals concern the mean finite-sample procedure contrast across this
DGP. They do not by themselves turn Delta into J, identify a causal effect, or
provide an interval for a particular saved dataset or split.

## Separation from bootstrap

The model-fitting procedure never samples rows with replacement. Any later
summary uses the 100 newly generated datasets directly; it does not bootstrap
the fixed dataset, its splits, or its test rows.

## Completion checks

The run must verify source and input hashes, all 100 outer datasets, all 20
complete partitions per dataset, one target permutation per repeat, all 72
entry types, 144,000 raw rows, and 228,000 valid model fits. The analysis must
verify 100 dataset means for every entry and retain the 20 raw split values.
