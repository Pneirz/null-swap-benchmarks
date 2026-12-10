# Fixed-data XOR check through order 2

Version: fixed-dataset-xor-order2-v1. Root seed: 2026090828.
Fix this design before running it. This is a small, descriptive follow-up to
the exact fit-reuse checks, not a calibration study or a confirmatory result.

## Data and questions

Save one 128-row, three-input dataset for each of two cases. Draw independent
inputs X0, X1, X2 uniformly on (-1, 1). Let Q = 2 XOR(X0 > 0, X1 > 0) - 1 and
T = 2 I(X2 > 0) - 1. Draw Y = I(U < 0.5 + 0.2 Q + c T), with U uniform (0, 1).
Use c = 0 (xor_noise) and c = 0.25 (xor_signal). The cases share X and U, so
their outcomes form a paired comparison, not two independent dataset replicates.
Save X, U, both Y arrays and both response probabilities before fitting.
Do not redraw data for splits, learners, permutations or failed jobs.

This has the same population law as the first three inputs of the earlier XOR
pilot, but uses a new, declared seed and 128 TOTAL rows, not 128 training rows.
Do not compare its scores to that pilot as a pure change of implementation.

Question: with the intended observed-column null, how do LOCO and null-swap
respond to the XOR pair, an input with no signal, and an added main effect?
Check learner limits with logistic regression, a forest, and a forest given the
known XOR rule. Keep all signs. Do not require null-swap to beat LOCO.

## Fixed evaluation plan

- Twenty distinct 60/40 partitions of all 128 rows: 76 train and 52 test.
  Rounding explains the small departure from 60%. No replacement within a split.
  Both cases, all learners and all entries share these saved partitions.
- One saved permutation of observed TRAINING values per target and repetition:
  20 x 3 = 60 permutations, reused across contexts, cases and learners. Leave
  test inputs and labels unchanged. Do not draw fresh null values or test rows.
- All three singleton and six directed pair entries: 9 per repetition,
  180 per case/learner, 1,080 records overall. Order counts include the target.
  There is no context containing all three inputs. This does not test XOR3 or
  dilution by a large context; the exhaustive small pairs are the present scope.
- Canonical sorted columns, cached original fits, and the same learner seed
  within each repetition across all arms, cases and learners. Seed labels follow
  the runner. Four hidden Python processes each handle five COMPLETE repetitions.
  Each forest uses one internal job and each process uses one native math thread.
- Logistic regression: C=1, intercept, no scaling, max_iter=2000; no tuning.
  Forest: 100 trees, sqrt feature sampling, min_samples_leaf=5, bootstrap=True.
  Known-rule forest: the same settings, plus Q recomputed from the current inputs
  when both XOR columns occur. Otherwise add a constant zero column. Recompute Q
  after a null permutation; never retain the original Q in the null arm.
  This representation changes feature sampling too. It is a diagnostic control,
  not a blind interaction search or a clean estimate of the effect of Q alone.
- LOCO uses a refit on the context. Empty contexts predict the training mean.
  Nonempty fits: 1,800 with reuse, versus 2,880 for direct three-arm evaluation.
  Internal forest bootstrap does not turn the outer splits into a bootstrap.

## Scores and population reference

Save original, context and null risks under both RMSE and Brier (mean squared
probability error). Null-swap delta = risk_null - risk_original; LOCO G =
risk_context - risk_original. Their difference epsilon = G - delta measures
context risk minus null risk. Check this identity on every record, on both scales.

The known Bayes Brier risk reduction J is 0.04 for target 0 with context {1}
and for target 1 with context {0}; it is c^2 for target 2 in every allowed
context, and zero otherwise. This follows by averaging over the independent
signs of the inputs. J is a population reference, not the true value of a
finite fitted-model contrast. In particular, do not plot 0.04 as an RMSE truth.

Report every repetition, plus mean, sample SD, min, max and positive counts
for every declared entry. Show paired changes when adding the XOR partner and
null-swap minus LOCO. These are descriptive split summaries. The same rows recur
across repetitions, so do not divide the split SD by sqrt(20) to claim a
population confidence interval. A positive score where J=0 is not by itself
a false rejection: this run has no rejection rule. Preserve it and report it.
Do not widen bands after seeing scores to make zero fall inside them.

## Integrity and stopping

Hash the protocol, runner, dependencies, saved data and split plan before fitting.
Each completed task writes all nine entries and a hash/fit-count receipt. Resume
only unchanged inputs, sources and software; never select seeds or cases by signs.
Validate all 120 tasks and all 1,080 entry identities before marking completion.
Count actual fits, check the risk identities, and keep failed logs/checkpoints.
Record any failure; stop on invalid predictions, convergence failure or bad hashes.
Keep the prior oracle-law pilots separate. Do not update their figures or sources.
Report this run alongside the earlier oracle-law experiments.
