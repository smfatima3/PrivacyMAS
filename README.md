# PrivacyMAS

**When Is Private Feedback Worth Its Cost in Multi-Agent Coordination?**

[Read the paper](paper/PrivacyMAS.pdf) · [Project page](https://smfatima3.github.io/PrivacyMAS/) · [Source](paper/PrivacyMAS.tex) · [Corrections](CORRECTIONS.md) · [Download the repository](https://github.com/smfatima3/PrivacyMAS/archive/refs/heads/main.zip)

A team can spend some of its privacy budget finding out which report to request. Does that information justify reducing the precision of later messages? We study a linear aggregate, a posterior estimator that can omit agents, and a sequential scheduling policy that uses private answers to decide which question to ask next.

![Paired changes for scheduling and private model routing](paper/empirical.png)

* **Linear decisions.** In the specified all-pairs forecast model with fresh Laplace reports, every positive pilot charge hurts optimal squared regret up to a pooled budget of 8.76661246. This number is a class-specific bound. It gives no recommendation for deploying a privacy budget.
* **Routing.** With posterior estimation and silence, a single privately selected reporter beats every fixed allocation at a budget of 4 in a specified four-agent population.
* **Scheduling.** For independent block probabilities of 1/4, a sequential policy strictly beats continuous fixed splits in the same randomized-response menu. A separate test on 5,461 held-out weather pairs gives a 10.53% regret reduction at budget 8. The interval at budget 4 includes zero.
* **Monitoring.** Among 12,161 held-out monitoring cases, two fixed reports outperform a paid wind forecast at budget 8. The observations are real, while both the scheduling problem and the monitoring decision are modeled.
* **Language.** We executed 512 new local classifications with two larger readers. We also replayed four published models on 11,759 matched questions, holding out 9,344 for evaluation. A routing improvement over simple voting at budget 12 disappears against a stronger fixed decoder.

This is a research preprint. It substantially revises the [SEA 2025 workshop paper](https://openreview.net/forum?id=AfHTLlQvIk). The current results supersede earlier utility, success-rate and domain comparisons for this study. [The evidence review](CORRECTIONS.md) describes why. The mathematical and computational work involved AI assistance. The reader should distinguish independent implementations from external peer review.

## Quick start

Use Python 3.13 with assertions enabled. From the project root, install the pinned dependencies in a virtual environment. All verification and default replay commands operate on included data without network access.

~~~sh
python -m pip install -r requirements.txt
python check.py
python replay.py
~~~

The quick check reads the distributed results and verifies headline quantities. The second command adds independent mathematical checks, rational bounds, transcript reconstruction, held-out model checks and the aggregate historical diagnostic. To regenerate the tables and figures, work in a fresh copy. The following command overwrites generated CSVs, plots and hardware-specific timings, then runs the checks.

~~~sh
python replay.py --regenerate
cd paper
tectonic PrivacyMAS.tex
~~~

The paper uses NeurIPS 2025 preprint styling with nine main pages. A fresh TeX installation may download fonts and packages. The supplied PDF already includes the references and appendices. The project page is the static docs directory. To mirror a newly compiled PDF there, run `python publish_docs.py` from the root. No web server, external fonts, API keys or analytics are needed.

## Reproduction guide

| Study | Code and data | What is reproduced |
|---|---|---|
| Linear allocation and posterior risks | [sim](sim/) and [sim/posterior](sim/posterior/) | Matched simulations, seeds, numerical optimization, integration and grid bounds |
| Theory verification | [referee](referee/) | Symbolic identities, independent numerical calculations, exact rational certificates and a second implementation of the scheduling proof |
| Real station scheduling | [scheduling](scheduling/) | Paired observations, transcript trees, budgets, annual results and robustness tests |
| Monitoring | [field](field/) | Discretized sufficient counts, validation-selected policies and monthly estimates |
| Model prediction replay | [panel](panel/) | Four published response sets aligned by case, fixed subsets, fitted Bayes control and paired intervals |
| Direct inference | [llm](llm/) | Candidate probabilities, prompt hashes, held-out predictions, alternative readers and private voting |
| Partitioned-evidence pilot | [text](text/) | Original 0.5B label scores, calibrated voting, routing and ceiling |
| Diagnostics | [diagnostics](diagnostics/) | Matched-budget repetitions, disagreement, distinguishability and calibration |
| Provenance | [audit](audit/) | Historical aggregates, corrections and reproduction scripts for investigators with the original archive |

For fresh local model inference, see the [inference instructions](llm/README.md). To repeat the earlier pilot, install the separate optional requirements-inference.txt for your platform and follow [the pilot guide](text/README.md). Model downloads and data reconstruction are optional. The checked-in datasets contain the observations or sufficient statistics and case-level predictions needed to reproduce the reported analysis. The repository excludes model binaries, raw abstracts and finance sentences, unpublished source archives and third-party reasoning traces.

## Interpretation and reuse

Each comparison represents a separate hypothetical public transcript. The protected unit generally covers an entire episode, with public context held fixed. Running many policies on the same sensitive case would require further privacy accounting. These scripts evaluate public data and use reproducible simulation seeds. They are unsuitable for protecting confidential inputs in production.

The [Apache 2.0 license](LICENSE) applies to the original software. Third-party materials retain their own terms. Cite the sources and preserve attribution when reusing data. [UCI monitoring data](https://doi.org/10.24432/C5RK5G) and [the aligned model predictions](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions) carry CC BY 4.0. [NOAA GHCN-Daily](https://doi.org/10.7289/V5D21VHZ) provides the U.S. weather observations. Financial PhraseBank-derived records carry [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). PubMedQA identifiers and numerical results refer to the [original dataset](https://github.com/pubmedqa/pubmedqa). Each study directory documents sources, transformations and evaluation limits. No model weights are distributed.
