# Open review of PrivacyMAS

Please review **any theorem, proof step or experimental result** in the [current paper](paper/PrivacyMAS.pdf). A check of one claim is welcome. [Open a public review issue](https://github.com/smfatima3/PrivacyMAS/issues/new?template=proof-review.yml) with the claim, your reasoning and any evidence that would help someone repeat the check.

Maryam Fatima’s [original paper](https://openreview.net/forum?id=AfHTLlQvIk) was accepted at the SEA Workshop at NeurIPS 2025. **This extension is unreviewed.** The analysis, code and review materials were prepared with AI assistance. The [corrections](CORRECTIONS.md) explain which earlier findings the extension revises.

## Where to start

Choose a claim below or follow the [reproduction guide](README.md#reproduction-guide) to another result. If possible, derive the claim or run your own analysis before comparing with the supplied scripts. The labels in the table identify the corresponding LaTeX source even if page numbers change.

| Claim | Questions to investigate |
| --- | --- |
| [Transcript accounting](paper/PrivacyMAS.tex) · `prop:dp` | Hold the public context fixed and replace all private inputs of one case together. Who can see each message, decision and cost? Check common support, conditional likelihood ratios, stopping rules and the maximum spend on every path. |
| [Theorem 1](paper/PrivacyMAS.tex) · `th:one` | Derive the conditional squared loss including the cross terms. Where do positivity, a common coefficient law and fresh independent noise enter? At equal reporting budgets, exactly when do the two allocations tie? |
| [Theorem 2](paper/PrivacyMAS.tex) · `th:two` and [sharpness](paper/supplement.tex) · `app:sharp` | Under the all-pairs channel, derive the likelihood range and minimize the chord bound. Why is the inequality strict at the critical budget? Does the limiting construction give a finite example with positive weights above it? |
| [Optimal subset](paper/experiments.tex) · `prop:subset` and [pilot cost](paper/unique.tex) · `prop:unique` | Does symmetrization preserve the prior and attain the proposed vertex? Check the derivative signs that separate the unique threshold minimum from the stationary points above threshold. |
| [Posterior risks](paper/supplement.tex) · `app:post` and [routing certificate](paper/certificate.tex) · `prop:certificate` | Condition on the pilot, priority and costs. Check the two tails, degradation argument and orientation of the endpoint bounds. Do they cover silence, real-valued fixed allocations and independent mixtures? Does one routed policy work across the whole reliability interval? |
| [Theorem 3](paper/applications.tex) · `th:joint` and [scheduling proof](paper/scheduling.tex) · `app:cont` | Under the independent block model, why does rounding costs and odds upward give a lower bound for fixed policies? Check exchangeability, arbitrary transcript decoders, silence and mixtures. Can the sequential tree use its lower odds within budget? |
| [Choice followed by voting](paper/ceil.tex) · `prop:choice` | Check which reader reports after index randomization and how the final label is used. Would a decoder that also uses the index as evidence satisfy the same ceiling? |
| [Station replay](scheduling/), [monitoring](field/) or [language results](panel/) | Identify the held-out cases, information available at decision time, fixed comparator and unit of uncertainty. Recompute a paired difference or test a sensitivity assumption. The station replay uses observed weather, while Theorem 3 assumes independent block bits. |

## Comparing calculations

The [verification guide](referee/README.md) lists the scripts and their assumptions. The [standalone scheduling tree](referee/witness.py) needs only Python’s standard library. From the repository root run `python referee/witness.py`.

* **Theorem 2.** Check that the critical budget lies in [8.766612461355, 8.766612461356].
* **Posterior routing.** At budget 4, verify outward rounding of the fixed lower bound 0.04789855 and the common routed upper bound 0.04695716 for reliability from 4/5 through 1.
* **Theorem 3.** At budget 8, the claim is fixed regret above 0.17853 and feasible sequential regret below 0.17117. The tree checks only the sequential inequality. For a separate count of the relaxed fixed designs with $h$ active sites, extract the coefficient of $u^h x^{31+h}$ in $\prod_{n=1}^{35}(1-u x^n)^{-3}$. Each cost has three question types. Identical cost and question pairs are interchangeable. The counts for one through four sites are 3, 144, 2,448 and 22,065. Verifying the minimum regret among those designs requires a separate calculation.

## Sharing a finding

In the [public issue](https://github.com/smfatima3/PrivacyMAS/issues/new?template=proof-review.yml), identify the version you checked with a commit, archive hash or PDF hash if available. Give a source location and show the decisive step, counterexample or reproducible calculation. Include changed assumptions and the scope of your conclusion. Public data or a synthetic example will help others check the result safely.
