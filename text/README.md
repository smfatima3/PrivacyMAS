# Earlier partitioned-evidence pilot

The supplied numerical file contains 64 examples per dataset with four contiguous reader segments per case, a full-context view and an empty-evidence view. It predates the larger disjoint local trials. Use the first 16 examples for calibration and 48 for testing. The published replay command skips fresh inference.

To reproduce inference, install requirements-inference.txt including a compatible PyTorch CPU build and Transformers. Use a fresh copy and move scores.csv out of it before starting, since existing rows are treated as a resumable cache. Run in this directory.

    python fetch.py
    python score.py 64
    python analyze.py 64
    python diagnose.py

The [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is pinned. The original run used CPU inference on two threads. Predictions normalize over three candidate label tokens. Source identifiers refer to zero-based original file rows for finance and PubMed IDs for biomedical questions. Independent segment readers share parameters. A selector with internal access to all predictions releases a randomized index, followed by a randomized label. The scripts compute the conditional expectation over those channels. Evaluation of public data is separate from a privacy-protected deployment.

The data are from [PubMedQA](https://github.com/pubmedqa/pubmedqa), Jin et al., and the all-agree subset of [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), Malo et al. Deduplicated, sampled and scored PhraseBank records retain [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The source text and weights are omitted. Dataset and weight digests are in fetch.py.
