# Finite-control experiments v1

Date: 2026-09-07. Design written before the new simulation outputs were inspected.
These studies test risk contrasts, not a new independence test. Forest results
are a development pilot. Keep every declared case, including adverse results.

## Common contract

Use the same training rows, learner rule and unmodified test observations for
the original, context-only and null fits. Generate a fresh target from its known
conditional law in training only. Keep n unchanged. Average null risks, not
null predictions. Report G = R_context - R_original, Delta = R_null - R_original
and epsilon = R_context - R_null. LOCO names G throughout.

All inputs to be replaced here are independent of the retained context. Thus
their oracle conditional null is their known marginal law. This protocol does
not cover estimated conditional generators, outcome proxies or weighted samples.
Original and null forests share a learner seed; independent seeds control data,
test rows and null generation. Independent generated datasets are the units for
Monte Carlo standard errors. Null repetitions and folds are not extra datasets.
No context search or tuning uses the test set. No significance claim follows
from a positive mean or from the displayed Monte Carlo error bars.

## A. Gaussian least squares: exact finite-sample separation

X has d independent standard normal coordinates. Y = X beta + e, where
e ~ Normal(0,1), beta[0] = 1 and the queried last coordinate has coefficient b.
Other coefficients are zero. Fit ordinary least squares without an intercept;
the known population means are zero. The loss is squared error, not binary
Brier loss. Require n > d + 3 for the moments used in the Monte Carlo study.

Fix (n,d,b) to (64,4,0), (64,4,0.2), (64,48,0), (64,48,0.2),
(64,48,1), (256,48,0.2). No case may be dropped after inspection.
Use 1,000 independent training datasets and 20 null draws per dataset.
Evaluate exact population risks of each fitted coefficient vector, as well as
risks on 1,024 fresh test rows. No test simulation is needed for exact risk.

Writing t = b^2 and sigma^2 = 1, the expectations over new training sets are:

```text
J       = t
E R_f   = sigma^2 * (n - 1) / (n - d - 1)
E R_s   = (sigma^2 + t) * (n - 1) / (n - d)
E R_0   = (sigma^2 + t) * (n - 1) / (n - d - 1)
E Delta = t * (n - 1) / (n - d - 1)
E G     = (n - 1) / (n - d) * (t - sigma^2 / (n - d - 1))
```

The usual inverse-Wishart moment gives these expressions. Under the null fit,
the original queried coordinate contributes independent residual variance t.
The reference fits and its null use the same d independent Gaussian inputs.
For a fitted coefficient vector a, the exact test risk is sigma^2 + ||beta-a||^2.
The context fit has zero coefficient in the removed coordinate. These identities
also supply executable tests. Delta need not equal J in finite samples.

At n=64,d=48,b=0.2 the predicted means are G=-0.105 and Delta=0.168,
while J=0.04. This is a designed analytical control, not a discovered optimum.
LOCO correctly measures the finite procedure's inclusion utility in this case.

## B. Forest noise: coordinate versus block

Use n=100 and five Gaussian signal inputs with covariance Sigma[i,j]=0.35^|i-j|.
All five signal coefficients equal 1. Set residual variance to Var(sum X)/SNR,
with SNR in {0.1,1}. Add q in {1,16} independent Normal(0,1) inputs. Compare:

- One noise coordinate with all remaining inputs retained.
- The whole noise block against the five signal inputs, for q=16 only.

The block is an auxiliary group contrast, not evidence for each coordinate.
J=0 in each case. Use 100-tree regression forests, leaf size 1, bootstrap,
unlimited depth, and either max_features=1.0 (bagging) or max_features="sqrt".
Use 30 independent datasets, 8 null draws and 4,096 test rows. Report raw MSE
and contrasts divided by the known Var(Y), so scales across SNR are readable.

This adopts a signal/noise design from Mentch and Zhou (2022), Section 3. It is
not a literal reproduction of their Section 5 test: our null changes training
only and we do not run their test of significance.
Reference: Mentch and Zhou (2022), Section 3.
Noise may or may not improve a stated forest rule. Report either outcome.

## C. XOR extraction with other inputs

Generate 67 independent Uniform(-1,1) inputs. Let Q = XOR(X0>0,X1>0),
H = 2*1[X2>0]-1 and P(Y=1|X) = 0.5 + 0.2*(2*Q-1) + c*H.
Use c in {0,0.25}, yielding pure XOR and mixed independent signals. This is
an analytically tractable XOR extension.
In both families the queried X0 has J=0.04 when X1 is present. Adding independent
noise or the additive signal X2 does not change that J under Brier loss.

Use (n,k) in {(128,0),(128,64),(512,64)}, where k noise columns actually enter
the expanded fit. Query X0 with S={X1} and S={X1,X2,X3,...,X_(k+2)}.
Data and null seeds omit k so comparisons at the same n retain the same signal,
outcomes and rows. This is fixed-context extraction, not discovery of the pair.

Use logistic regression C=1,max_iter=2000 as a limited-capacity control;
100-tree classification RF, min_samples_leaf=5,max_features="sqrt"; and
the same RF with the known Q added as a representation control. Recompute Q
after target replacement. The augmented RF has prior knowledge of the pair and
is not a feature-discovery competitor. Record effective input dimension and mtry.

Use 30 independent datasets, 8 null draws and 4,096 test rows. In addition to
G, Delta and epsilon, report Brier excess over the known conditional mean,
Delta-J, and the learnt XOR probability contrast, whose population reference
is 0.4. Calculate the latter on a separate fixed grid of four XOR quadrants,
holding the other inputs fixed across quadrants and averaging over 256 fresh
within-quadrant/context draws. This avoids confusing a ranking with learning.
Report paired changes from the small to the expanded context by dataset.

## Execution and outputs

Technical smoke tests use a separate seed/output and 2 datasets, 2 null draws,
10 trees and 128 test rows. Their results do not enter the main summaries.
Check runtime before the full pilot; reduce only a declared precision budget
if needed, never remove cases based on signs or rankings. Record any change.

The runner records the full design, software versions, source and protocol
hashes before fitting, then saves dataset-level and null-level records, errors,
Monte Carlo summaries, paired context changes and output hashes. An existing
run directory is refused to protect prior results. Save failed fits with their
case and dataset, and do not call an incomplete run complete.

The Gaussian study validates an exact expectation and supplies a counterexample
to universal equality. Forest pilots assess whether the mechanism extends;
they do not establish publication readiness, calibrated information inference
or superiority over prior replacement methods.
