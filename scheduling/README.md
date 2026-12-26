# A scheduling decision across four sites

This is a replay on observations. Each site knows whether a proposed job is blocked on each of two days. Choosing a day costs one per blocked site plus 0.1 if it is the second day. Deferring costs 0.9. The data, dates and meteorological observations are public. The joint protected case and transport of messages are experimental assumptions. There are no actual workers or user calendars in the data.

## Data provenance

Menne, M.J. et al., [Global Historical Climatology Network – Daily, Version 3](https://doi.org/10.7289/V5D21VHZ), NOAA National Centers for Environmental Information. U.S. precipitation for 1960–2024 at USW00094728, USW00094846, USW00024233 and USW00012839. See [GHCN Daily documentation](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt) for source conventions. The derived observations cover only these U.S. locations. Cite NOAA and the source product when reusing them. No endorsement is implied.

Each row of pairs.csv has the two local dates followed by two PRCP values (tenths of a millimeter) for each station in the order above. Start on Jan 1 within each year, drop unpaired last days and pairs with negative, missing or quality-flagged precipitation. The quarter of the first date is public. All four site records for a given pair may change together. A wet day is at least 10 units in the primary analysis. The first 6,379 pairs through 1994 fit four separate priors. The remaining 5,461 evaluate the policies. The eight-bit eligibility rule uses complete cases. Privacy is conditional on eligibility.

## Reproduction

Run in this directory. Source retrieval is optional.

    python run.py
    python check.py
    python ../referee/continuous.py

The first command fits and evaluates all designs offline. The second reconstructs the principal transcript trees and checks their leaf probabilities using the recorded queries. The last uses an independent, stylized distribution and rational bounds. To fetch today's NOAA originals and verify the historical extract, use python derive.py in a separate copy. The raw files evolve. The extraction checks the normalized released observations and refuses to replace them if they differ unless --replace is given. sources.json contains the original file hashes.

## Outputs

* results.csv compares expected regret, probability of dispatch to a completely clear day (completed), probability of attempting the job, optimal-action frequency, queries, reply bits and expenditure. Estimates integrate the exact response distribution. Inference uses paired year clusters and adjusts 12 tests. years.csv contains the cluster means and sizes.
* plans.csv describes the fitted schedule by quarter. The 8-unit fixed and pilot-batch plans are selected over all partitions and choices of question. fixed16 doubles the grid resolution at budgets 4 and 8. The sequential tree sits in transcripts.csv, so its plan field is null.
* transcripts.csv has one row per leaf for the three main policies and a small additional control sample. Steps carry zero-based site, units, question (0 first, 1 second, 2 both), reply (binary or 2 × first + second). In the pilot-batch plan dictionary, the output key uses internal typed indices 0–1 for first, 2–3 for second and 4–7 for both. accounting.csv reports fitted risks, leaf counts and maximum log likelihood ratios.
* nonprivate_bounds.csv computes the empirical optimum for a noiseless subset, fitted and evaluated on the test sample solely for a lower bound. pivotal.csv gives observed pairs of worlds that change the optimum at each site. synthetic.csv uses independent block probabilities of 1/4.
* stricter applies a 0.2 mm threshold at test with policies frozen. false_site complements the first site's two bits without changing the target. The central and per_site controls change trust and adjacency respectively. The oracle operates with the whole state. These controls are excluded from the matched-policy family.

The algorithms serve small teams. The state space grows exponentially with sites. The paper states a finite-menu guarantee, without a scalability or deployment claim.
