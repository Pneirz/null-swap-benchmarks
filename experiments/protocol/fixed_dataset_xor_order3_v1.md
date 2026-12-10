# Fixed-data XOR extension through order 3

Version: fixed-dataset-xor-order3-v1. Declared on 2026-09-09, after reviewing
the order-2 results. This is a descriptive extension, not a confirmatory study.

## Inputs and fixed decisions

Read only the complete run `fixed_dataset_xor_order2_v1_20260908`. Verify its
source, input and output hashes before use. Reuse its `fixed_datasets.npz` and
`split_plan.npz` without calling any data, split or permutation generator.
Use both cases, all three learners and the same learner seeds as that run.
There are 128 rows per case, three inputs, twenty distinct 76/52 partitions,
and one saved training permutation per target/repetition. The two cases share
X and the uniform draw used to form Y; they are not independent replicates.

The only scientific change is max_order=3. Exhaust all 12 directed entries per
case/learner/repetition: three singletons, six pair entries and three triple
entries. Thus 1,440 records include a repeated 1,080-record order-2 prefix and
360 new order-3 records. Never count the prefix twice as scientific evidence.

Recompute the entire map with the frozen cached core and check all 1,080 prefix
records against the saved order-2 scores, tolerance 1e-12 with zero relative
tolerance. Report the actual maximum difference, including CSV round-off.
Same canonical columns, train-only permutations, unchanged test observations,
common learner seeds, logistic C=1 and 100-tree forests with leaf size 5 and
sqrt feature sampling. There is no tuning or test-driven choice of entries.

Use two independent hidden Python workers, ten complete repetitions per worker,
one native math thread each and one internal forest job. This reduces concurrent
memory use after the prior run's MemoryError. It does not change the experiment.
Count 19 nonempty fits per task, 2,280 fits over 120 tasks. The 480 additional
fits beyond the old map are one original triple fit and three null fits per
task. We intentionally recompute the prefix to check reproducibility.

## Questions and references

For target 0, compare context {1} with {1,2}. For target 1, compare {0} with
{0,2}. The population Bayes Brier reduction J stays 0.04 in both contexts and
both cases. For target 2, report all contexts, including {0,1}: J=0 for the
noise case and J=0.0625 for the main-effect case. These formulas follow by
averaging independent input signs. They refer to optimal population Brier risk,
not to the true value of each finite fitted-model contrast or to RMSE.

Save every score on both scales. For each XOR target/repetition, save the
paired change (triple minus pair) in null-swap, LOCO and their difference.
Report means, sample SD, min/max and sign counts, with all repetitions plotted.
Keep positive and negative changes. Do not claim XOR must weaken with one added
input; either outcome is valid. Also report the original/null/context risks so
changes in the reference arm remain visible.

The known-rule forest receives an XOR term recomputed after each permutation.
It also changes feature sampling (three vs four inputs in the full model),
so it is a representation control, not blind discovery or an isolated test
of adding that term. This design uses a two-input XOR plus a third variable,
not a three-way parity response. Three inputs do not test high-dimensional loss.

## Integrity and limits

Freeze the new runner and this protocol, without editing older frozen sources.
Save per-task CSVs and hash receipts; resume only the same data, sources,
software and plan. Verify the full entry identities, risk identities and actual
fit counts before completion. Keep failure logs. Check all prefix records.

Reuse of test rows across repetitions means these are not 20 independent
datasets. The split SD/range is descriptive; do not label it a confidence
interval or force it to include zero. There is no rejection rule or claim of
joint error control in this run. Report this run alongside the earlier
oracle-law experiments.
