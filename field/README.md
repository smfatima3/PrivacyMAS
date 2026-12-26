# A coordinated action from measured station reports

The decision maker estimates a weighted fraction of elevated PM2.5 readings using binary messages from separate monitoring sites. All sensor readings and wind measurements come from the public UCI archive. The private reporting boundary, decision objective, grouping and timing are experimental assumptions. This benchmark makes no health, deployment or operational safety claim.

## Source and licensing

Song Chen (2017), [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), UCI Machine Learning Repository, [source record](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCI credits the Beijing Municipal Environmental Monitoring Center for pollutant data and the China Meteorological Administration for meteorology. A nearby weather station supplies each site's meteorological variables. Observations from different sites are correlated. The processed CSV data here are distributed under CC BY 4.0 with the same attribution. Transformations include pooling, discretizing, grouping, temporal splitting and computation of risks. No affiliation or endorsement is implied.

The source archive contains 420,768 station records at 12 sites. We preserve the smallest aggregate table sufficient for the reported experiment and exact verification. It is not a differentially private public release. The original source is public.

## Reproduction

The reported run used Python 3.13 and NumPy 2.3.0, single-threaded. No large model, accelerator, API key or network connection is needed for evaluation. Run in the field folder. CSV-generating scripts overwrite corresponding results.

    python evaluate.py
    python verify.py

To independently derive panel.csv, coverage.csv and sites.csv from the source, install requests and run the following before evaluation.

    python prepare.py

The optional first argument to prepare.py can be the local UCI ZIP. The archive is read in memory only. The expected SHA-256 is b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4. The normalized panel SHA-256 is eafe2fdf13f0c989e04528bbb8d52216852676b04d9f9a0bfd3f387b733acf4c. Prepare checks every timestamp and station name. Evaluate checks the transformed panel hash after normalizing line endings.

## Units, eligibility and target

Use all twelve sites in three fixed quartets. Site order in each quartet is listed in sites.csv. The groups separate sites with matching initial wind sequences so that one meteorological series does not dominate a team by duplication. This is one design, not a representative random sample of groupings. Pair hours (00,01), (02,03), …, (22,23) on the archive's clock. The first hour supplies the four PM2.5 readings and current wind speeds. The second supplies the four future wind speeds. Discard a quartet-hour if any of these twelve required measurements is absent. No interpolation or forward filling is used. Coverage.csv records complete and missing counts and ties for fastest wind. Presence of a complete record is public in the model.

The first two years, 2013-03 through 2015-02, are public fitting data. Compute each PM2.5 cutoff using its valid first-hour training observations, including those with missing information at other sites. Use NumPy's 75th percentile with linear interpolation. The next twelve months supply policy validation data. The final twelve months, 2016-03 through 2017-02, are held out until scoring. Count tables in panel.csv encode the month, group, four-bit mask X, current fastest wind index G and future fastest wind index J. Bit i is 1 if and only if site i's contemporaneous PM2.5 exceeds that site's cutoff. Indices start at zero, and site zero is the least significant bit. Wind ties use the first index in a cyclic order starting from the global pair number modulo four, with identical ordering for both hours. Cases overlap across teams in calendar time, not in station identity.

The target S gives weight W to the flag of J, and (1-W)/3 to each other flag. For W = 0.25 it is the unweighted fraction. At W = 0.8 it is a modeled dispatch priority. Squared error equals quadratic team regret. The second metric is agreement of whether the action and S are at least one half. Only MSE is optimized. The synthetic independent-uniform prior and linear Laplace estimator assumptions in the main paper do not hold here.

## Private mechanism and exact evaluation

A separate forecaster, trusted with G, emits an index H by four-category randomized response at cost c. This models an agency that knows the current wind ranking. Site inputs and wind observations are not interchanged. A site's bit is reported by binary randomized response at its assigned cost e, preserving the true bit with probability exp(e)/(1+exp(e)). A zero allocation suppresses a message. Evaluation can integrate over an independent fair dummy bit in its place without changing the decision. H precedes the reports. J becomes public afterwards. Publishing the raw forecast in the free-forecast diagnostic changes the privacy assumption.

Each case replaces G and all four flags, holding team, completeness, public fitting and validation data and J fixed. For each realized history the index costs c and the binary messages cost at most B-c in total. Conditioning all worlds on the same H makes allocations deterministic, and the product likelihood ratio is at most exp(B). Visibility of the future wind ranking is assumed exogenous. Privacy does not protect information inferable from it. No private guarantee is claimed for historical fitting, policy selection or the publication of measured public data. Reusing a case across policies or releases would require composition.

For each team, estimate a joint probability table over J, G and X from training cases with 0.5 added to every cell. For a received pilot h sum the fitted cell mass over G with weights P(h|G). Multiply by the conditional likelihood of the received binary string and normalize. The action is the expectation of S under this distribution. The fixed policy uses the marginal over G. The table automatically preserves dependence among site flags, the priority and the forecaster. Conditioning on H makes the pilot useful for estimation as well as allocation. The paid_blind control uses H only for choosing expenditures. The optimizer enumerates pilot outputs and all 16 sensor outputs, computing validation expected squared loss with the fitted action. No test inputs are used in fitting or optimizing the menus.

The following menus are optimized independently per team and task with B in {0.5, 1, 1.5, 2, 4, 8, 16}. Large budgets give weak privacy. At B = 8, W = 0.8 the selected fixed costs in site order are (0,0,4,4), (0,4,0,4), and (3,0,5,0).

| Policy | Meaning |
|---|---|
| silent | Fitted posterior using J only. |
| single | Select the lowest validation MSE among four fixed singleton choices. |
| all_equal | All sites receive B/4. |
| subset | Select the lowest validation MSE among all 15 nonempty uniformly funded subsets. |
| fixed | Select among all 165 allocations in eighths, four additional equal triples and silence. |
| route | Spend B/4 on H, then allocate all remaining privacy to the named station. |
| paid | For each pilot price B/8, B/4 or B/2, select a remaining-budget fixed-menu design separately per output H. Choose the price minimizing validation risk. |
| paid_blind | Same search using a posterior that omits H from the prior, although allocations still depend on H. |
| optional | Select between fixed and paid on validation risk. |
| free_forecast | Observe G directly and optimize each conditional design at full budget. Not private for G. |

The optimization uses finite menus, not a continuous optimum. Ties to 14 decimal places favor the first option. Silence is first, followed by equal subsets in bit-mask order and then other splits in lexicographic order. Optional ties favor fixed. Paid ties favor lower prices.

## Results and uncertainty

- sites.csv, coverage.csv and panel.csv specify the full dataset after transformation.
- splits.csv records sample counts, the fraction with G = J and the frequency of within-team disagreement in each period. This last measure counts cases containing both flag values.
- policies.csv contains one row per team, budget, objective, policy and possible pilot output. Blank h indicates no pilot. The covered flag excludes the free-forecast benchmark. Each row records the per-site assignments, total cost and validation score.
- monthly.csv contains the conditional expected test outcomes for each month and team, with exact averaging over the privacy channels. Reporters count only active sensor messages. Cost includes the pilot if present.
- summary.csv aggregates these values by quartet-hour count. The ref column specifies the comparator. Differences use policy minus comparator. Pointwise descriptive intervals delete one whole test month across all teams at a time and use the paired jackknife standard error times a t critical value for 11 degrees of freedom. The interval treats months as blocks. It cannot account for all dependence across months, uncertainty in training or multiple testing. These are exploratory estimates.
- verify.py independently reconstructs the posterior using Kronecker products of binary channel matrices, sums direct squared losses and verifies all 5,040 monthly cells against the fast implementation. It checks the likelihood-ratio cap for each of the 378 covered selected designs by enumerating all 64 protected inputs and all possible index and report combinations. The 42 nonprivate forecast controls are only checked for probability normalization and risk.

## A finite-panel check on whether cooperation is necessary

For each fixed subset A, even a noiseless estimator limited to team, J and X restricted to A cannot have lower empirical MSE than the conditional sample mean within those cells. The elementary mean-square decomposition proves this without a probabilistic assumption. Stochastic postprocessing cannot improve on that lower bound. clean_subset_floor.csv minimizes that in-sample risk across subsets for each team and pools by case count. This diagnostic allows hindsight on test labels solely to bound the best possible fixed subset, never for predictive fitting.

For W = 0.8 the best one-site lower bound is 0.035264. At B = 8 the validation-selected fixed policies use two reporters, attaining 0.026386 squared regret. The selected single-site control gives 0.038376. Thus multiple site flags improve this specific decision even relative to an overly favorable single-bit comparator. Revealing G for free gives 0.021267, while the paid forecast gives 0.030144. Every validation comparison admitting a no-pilot option chooses that option here. The lower bound would not apply to arbitrary continuous site readings, other public covariates such as calendar time, communicating forecasters or adaptive site choices. It is an empirical property of this panel, not a population guarantee.
