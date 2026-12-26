# Corrections to the PrivacyMAS evidence

This repository supersedes the earlier experimental comparisons **for the claims in this revision**. The [SEA workshop record](https://openreview.net/forum?id=AfHTLlQvIk) is a separate publication. This note documents the scope of the revision and does not modify that record. The historical files have no complete manifest linking runs to source revisions. Statements about a code path apply specifically to [Trilemma at 7e95b68](https://github.com/anonymous-gihub99/Trilemma/tree/7e95b681bbdef0de2b2589ca31a0abde51c0542a).

## Which claims change?

| Earlier comparison | Evidence check | Treatment in the revision |
|---|---|---|
| Static privacy prevents improvements in coordination | The original argument needs a specified feasible set and a common comparison point. A constant private channel is always feasible. | Theorems 1 and 2 concern a fixed linear action and a paid relevance channel. Theorem 3 treats a different, finite scheduling menu. |
| 19.6% utility increase at a nominal privacy level of 1.5 | Saved means imply +19.62%. At the same setting, the logged adaptive levels average 0.208 and 2.968 in the two domains. A logged value does not establish the transcript cost. | Retire the equal-budget inference. Evaluate policies at a common cap, using identical losses and paired inputs. |
| Statistical significance of the sweep | The saved file has two runs per domain, 50 episodes each. The rank calculation pools 200 observations per arm across shared histories. | Retire the independent-run interpretation. Separate simulation error from held-out and time-cluster uncertainty. |
| Domain performance and p-values | Each original domain metric has one summary row. Generated Gaussian samples reconstruct all six archived probabilities to numerical precision. Original outcome sequences and independent labels are unavailable. | Withdraw these as evidence of medical, financial or compliance effects. The new studies are decision replays and text classification. |
| Resistance and runtime | The membership comparison gives 107.51%, 96.82% or 47.55% depending on the denominator and order of averaging. The archived scaling file ends at 100 agents. | Report explicit adjacent-input guarantees, message counts and measured simulation diagnostics. No deployment or sublinear scaling claim. |
| 98.3% at 200 agents in a follow-up technical note | 6,882 / 7,000 rounds to 98.3%. The note gives two baselines, 31% and zero. No matching trial ledger or implementation was available. The four weights total 1.13. | Exclude the historical comparison. Give a normalized score and test the effect of repeated communication on a separate controlled task. |

## Code paths behind the decisions

1. The [legacy sweep](https://github.com/anonymous-gihub99/Trilemma/blob/7e95b681bbdef0de2b2589ca31a0abde51c0542a/experiment_pipeline.py#L589-L654) applies different random multipliers to measured utility and to a privacy proxy by method. At 1.5, the ratio of the expected utility multipliers before clipping is 1.15 × 0.885 / 0.80 = 1.2722. This diagnostic cannot recover raw outcomes.
2. The [domain analysis](https://github.com/anonymous-gihub99/Trilemma/blob/7e95b681bbdef0de2b2589ca31a0abde51c0542a/statistical_analysis_fixed.py#L207-L225) generates samples from saved means and standard deviations. Run `python audit/aggregate.py` on the included historical summary to verify the six reconstructed probabilities. They describe simulated data.
3. The [baseline loader](https://github.com/anonymous-gihub99/Trilemma/blob/7e95b681bbdef0de2b2589ca31a0abde51c0542a/baseline_comparison_script.py#L501-L541) can return constants if records are missing. The available artifacts cannot identify which branch ran in each table.
4. The [noise path](https://github.com/anonymous-gihub99/Trilemma/blob/7e95b681bbdef0de2b2589ca31a0abde51c0542a/privacymas_core.py#L71-L88) uses a realized maximum. The [core reporting step](https://github.com/anonymous-gihub99/Trilemma/blob/7e95b681bbdef0de2b2589ca31a0abde51c0542a/privacymas_core.py#L369-L400) selects a local setting without passing it to the noise manager. The revision states a fixed sensitivity bound at every common history and accounts for the index and subsequent replies.

## Audit boundaries

The [aggregate checks](audit/legacy_checks.csv), [domain summaries](audit/domain_summary.csv), [p-value reconstruction](audit/synthetic_test_reconstruction.csv) and [file comparison](audit/commit_comparison.csv) are historical diagnostics. The last table uses archive-relative names for the three versions inspected. The core files matched the public version while the pipelines differed. No historical aggregate is an input to the new methods. The new evidence, code and public-data transformations are included separately.

To check a complete original archive if available, run `python audit/audit_legacy.py PATH_TO_TRILEMMA --out legacy_checks.csv`. The separate `audit/source_check.py` takes the unpacked pinned public tree, the parent of the historical trilemma folder and optionally the technical note. These two provenance scripts require the historical source trees. No third-party raw records or private directories are provided. The self-contained public check uses `audit/aggregate.py` and requires neither tree.
