# Four-agent forecast experiment

This is a synthetic one-episode decision problem with known data-generating law. It tests predictions about a specific class of private message releases. All agents' evidence may depend on one protected record. The aggregate pure-DP cap is a design constraint. The generator itself draws independent values to make ground truth available. Each method and budget describes a separate mechanism. Seed reuse is a Monte Carlo coupling across counterfactual runs. Releasing multiple counterfactual runs on one protected dataset would require further composition. The public simulator's pseudorandom generator is unsuitable for operational DP.

## Reproduction

The recorded environment used CPython 3.13.3, NumPy 2.3.0, SciPy 1.15.3. No outside files, data, web access or accelerators are needed. Run in a clean copy of this directory if preserving the supplied CSV files.

~~~sh
python simulate.py
python verify.py
~~~

The first command writes threshold.csv, plans.csv, cost_curve.csv, seeds.csv and summary.csv. The second reads summary.csv, checks the implementation and writes checks.csv. All files live beside the scripts. Floating-point optimization tolerances can lead to small platform differences.

## Protocol

Each replicate draws a uniform private prediction G over k agents. A later public priority J agrees with G with probability r and otherwise picks another agent uniformly. The value of J is exogenous and held fixed in adjacency comparisons. The joint sampling order specifies a distribution. No subsequent release of a protected label is permitted. In the perfect-forecast simulation G and the eventual public priority coincide. This is an optimistic bound on forecast value. The protocol still enforces the feedback channel's all-pairs constraint on its entire input domain. In particular it is conservative if G is inferable from public information.

Before J is available, a subset of size s receives elevated reporting budgets. The probability of a particular subset is proportional to exp(c) when it contains G and 1 otherwise. For s = 1 this is k-ary randomized response. For c = 0 the optimized policy omits feedback (s = 0). Given inclusion, or exclusion, the remaining indices are drawn uniformly without replacement. For each candidate policy, a report has the form X_i + Z_i / epsilon_i with independent unit Laplace Z_i. The ideal actions X_i are iid Uniform[0,1], independent of G, J and channel noise. A single record replacement can change each coordinate by at most 1. The realized cap is c + sum_i epsilon_i = B for all full-report policies.

Once J is known, the priority weight is W and the other weights are w = (1-W)/(k-1). The target S is the weighted sum of the true ideals. The unrestricted common action is the weighted sum of released values. Squared deviation from S equals excess quadratic team loss. Binary accuracy compares the events that action and S are each at least 0.5. The action is continuous and may leave [0,1] in the main experiment. The postprocessing controls alter that estimator.

## Cases and policies

- main uses four agents, W = 0.8 and r = 1. The shift case changes r to 0.8. The budgets in both are 0.5, 1, 1.5, 2, 4, 8, 10, 12, 16, 24, 32. Large values provide a weak-privacy stress test.
- fault changes agent 1's input to 1-X_1, preserving the original target. This fault adds (W^2 + (k-1)w^2)/(3k) to the ordinary linear squared risk. The budgets are 12, 16, 24, 32.
- equal sets W = 1/4. The pair and eight cases use k = 2 and k = 8 with W = 0.8. All three use r = 1 and budgets 2, 8, 12, 16, 24, 32.
- fixed uses all k reports and equal shares, optimal among fixed positive shares for this linear estimator by exchangeability and convexity.
- quarter pays c = B/4 using a singleton subset. adaptive jointly selects c and s for minimum predicted quadratic regret, allowing c = 0. Both allocate remaining shares proportional to the cube roots of conditional squared coefficients. stale uses the r = 1 design under r = 0.8. Optimization uses the known distribution and never fits to evaluation draws.
- Names ending in _clip clip each report to [0,1] before aggregation. Those ending in _post replace each report y by the posterior mean for a Uniform[0,1] input and independent Laplace noise. Equivalently this is the mean under a density proportional to exp(-epsilon |x-y|) on [0,1]. Under the fault the posterior assumes ordinary reports. Optimality of the linear shares is not asserted for postprocessed estimators.
- prior always acts at 0.5, with zero messages. one allocates B to agent 1 chosen before seeing J and fills missing values with the prior mean. one_post uses posterior shrinkage on that one release. central requires a trusted curator with access to all inputs after J and releases the weighted sum plus Laplace noise of scale 1/B. pooled uses the unperturbed inputs. The central and pooled comparators change the trust or timing model. In the fault condition, the two comparators see the corrupted input too.

## Numerics and files

- threshold.csv gives the smallest B for which the best positive-cost risk ratio reaches one, found by minimizing c/(1-sqrt(residual)) for each integer subset size. Search covers [0.001,32] in c. Each open neighborhood of a sampled interior minimum is refined with a bounded scalar minimizer. Both endpoints are checked. All reported minimizers are interior. These are numerical estimates.
- plans.csv records optimized c, subset size, individual shares and predicted risks for W in {0.8,1} and k in {2,4,8,16,32}. W = 1 is the limiting priority-only case. Each feasible subset size is searched over 2,001 cost points from 0 to B(1-10^-6), refining detected interior minima and retaining zero cost for ties to numerical tolerance. cost_curve.csv samples all three subset sizes at 0 to 95 percent cost in one-percent steps for the four-agent case at W = 0.8.
- seeds.csv contains one mean per independent Monte Carlo replicate and policy. Each replicate uses 4,096 episodes. NumPy default_rng takes SeedSequence([206196,k,seed]) for seed = 0,...,39. Policies and budgets share latent variables and base noise within a replicate. Dependence across conditions is intentional. A blank theoretical risk means the linear prediction is inapplicable or omitted.
- summary.csv aggregates 40 replicate means. The ref column gives the paired comparator. Delta equals the named policy minus ref. The lo and hi columns are pointwise two-sided 95% paired Student intervals with 39 degrees of freedom. Standard errors marked se apply to the individual mean. The two-sided paired tests compare quarter and adaptive with fixed over 11 main budgets and two metrics. Holm correction uses one family of 44 tests, assigning exact ties p = 1. The other rows are exploratory. No external preregistration is claimed.
- checks.csv independently enumerates private prediction, priority and subset combinations for main and shift. The share calculation uses numerical simplex-constrained SLSQP with symmetry between indices with equal membership. The direct_mse column is compared with the simulation's analytic prediction. The integrated_accuracy column evaluates binary accuracy without Monte Carlo, as detailed below.

## Numerical integration of binary accuracy

Condition on subset and priority. Let b_i = w_i / epsilon_i, independent of the input ideals. A sum of Laplace noises of scales b_i has the law of U-V, where U and V are iid sums of independent exponential waiting times with means b_i. For T with diagonal -1/b_i, superdiagonal 1/b_i and other entries zero, let a be the initial row (1,0,...,0) and let e be the column of ones. Then Pr(U>z) = a exp(Tz) e and the density at z is a exp(Tz)(-Te).

For margin m = |S-0.5| the probability of a flip is Pr(U-V>m) = a exp(Tm) R (-Te). The integral R of exp(Ty) e a exp(Ty) over nonnegative y solves T R + R T = -e a. This representation also handles repeated scales. The density of S at x is the sum, over subsets A, of (-1)^|A| times max(x-sum_{i in A} w_i,0)^(k-1), divided by (k-1)! times the product of weights. Symmetry about 0.5 gives the margin density. The script integrates flip probability over each polynomial interval with 12 and 24 Gauss-Legendre points and reports the absolute change. This is a resolution check, not a certified bound. The script also compares the posterior-mean formula to direct quadrature.
