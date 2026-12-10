# Fixed-dataset cache check v1

Date: 2026-09-08. The user clarified the design and asked to test exact fit reuse
on the smallest current dataset before launching larger studies. This is a
technical check, not a scientific calibration study or a new publication claim.

Generate one dataset from the existing small Gaussian design: N=64, p=4,
beta=(1,0,0,0.2), independent standard-normal inputs and residual variance one.
Here N means the total available rows, not the old pilot's training budget.
Save X, y and their hashes once. No new observations enter during evaluation.
Root seed: 2026090825. OLS has no intercept, as in the existing Gaussian control.

Create 20 distinct random 60/40 partitions of those same 64 rows, using 38 train
and 26 test rows after rounding. Each partition uses every row exactly once;
partitions reuse observations across iterations. No bootstrap forms these splits.
For each target and iteration, save one permutation of the 38 training positions
and use it across that target's contexts. Keep y, the other columns and test intact.

Check every directed entry through order 2, then through order 3 on the same
data, splits and permutations. These contain 16 and 28 entries, respectively,
each with 20 contrasts. No context sampling or significance filter is allowed.
Permuting a feature is a marginal training permutation, not a conditional sampler.

Compare three implementations: direct refits of original, null and context-only
models for every entry; cached original/context-only fits with each null still
refitted; and the same cached work across four threads, split by iteration.
Canonical sorted columns and identical learner seeds make each cached fit the
same computation as the direct reference. This is not a claim of bitwise
agreement with the old target-last K-fold code or the old oracle-null pilot.

RMSE is primary, matching the old null-swap loss. Also save MSE and the paired
LOCO/null-swap risk identities on both scales. The empty OLS context predicts
zero without fitting. Count actual nonempty fit calls. With LOCO included,
direct versus cached counts are 880 versus 520 through order 2, and 1600 versus
840 through order 3. For null-swap alone, direct counts would be 640 and 1120;
distinguish those savings from the three-arm comparison.

Verify all scores within absolute tolerance 1e-12, all 20 results per entry,
unchanged input arrays and files, and agreement of the order-2 prefix when the
order-3 work is added. Run one untimed pass and seven fixed timed rounds per
implementation and order. Rotate execution order. Keep every timing and report
median and range. Thread startup cost belongs in the parallel timing. Do not
claim that threading helps this tiny case unless the measurement supports it.

Report means, split SD and ranges as descriptive summaries. Reused observations
do not provide 20 independent datasets; no naive t interval or zero-calibration
claim follows. This test cannot establish speed or scientific performance for
large forests, nor recover order-3 signal from an order-2 search.
