# Four published model outputs on the same cases

This is a fresh communication-policy experiment on **existing model predictions**. No new 27B–120B generations were made. All items are English. Each model had the common benchmark question. This setting studies answer aggregation, with no claim of naturally distributed evidence.

## Attribution and transformation

* [gililior, MMLU-ProX evaluation predictions](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions/tree/7ed529332cc75dfa3700ee35cbfb802d54f779a3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive describes vLLM generation with answer extraction. Please cite the source when using the aligned votes and preserve attribution. The included prediction data and transformations are shared under CC BY 4.0.
* Weihao Xuan et al., [MMLU-ProX](https://arxiv.org/abs/2503.10497), [benchmark](https://huggingface.co/datasets/li-lab/MMLU-ProX). Question text and reasoning traces are omitted. The benchmark retains its original terms.

We align four model outputs by subject and question ID, check their document hashes, targets and exact-match scores, and retain only identifiers, target labels and filtered predictions. A question mark denotes a failed extraction. It is an explicit eleventh symbol and always scores as wrong before randomization. We keep all 11,759 questions. The 2,415 calibration items have SHA-256(PrivacyMAS-v1|subject|decimal_id) modulo 5 equal to zero. The remaining 9,344 are test cases for the protocol. Model training exposure is unknown.

## Reproduce

From this directory, run these offline commands.

    python evaluate.py
    python bayes.py
    python verify.py

Optional source rebuild uses python prepare.py with an optional input cache directory. It fetches the 56 files named in sources.json from the pinned revision, checks their digests and rebuilds votes.csv. The download includes generated text and is considerably larger than this derived dataset.

* models.csv lists accuracy and extraction failures by partition. subsets.csv gives all fixed equal-share candidates. results.csv covers both the full panel and the three-reader sensitivity check excluding GPT-OSS. subjects.csv provides disaggregated performance. Ordering in the columns and subset indices is Qwen, Gemma, Llama, GPT-OSS.
* Paid nomination uses the plurality of valid votes, then reader rank from calibration to break ties. If all votes are invalid, nominate the calibration leader. One quarter of the budget randomizes the index, the remainder randomizes the selected vote. The ceiling uses the gold label only as a diagnostic. A trusted-curator control sends the consensus once. The fixed voting reference breaks ties uniformly. All outputs marginalize the channels exactly.
* bayes_grid.csv and bayes.csv describe the additional fixed control, including unequal allocations, a fitted confusion model and test comparisons. This exploratory baseline was added after inspecting fixed voting. It uses calibration labels only for fitting and selection. All pointwise intervals condition on the fitted policies. results.csv gives Holm adjustments for ten paid-versus-voting comparisons only. Printed p-values of zero represent floating-point underflow.
* These are public benchmark answers with a hypothetical adjacency replacing the entire answer vector. Releasing a real protected vote table would violate this interface.
