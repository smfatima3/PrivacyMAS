# Direct inference on two larger local readers

A standard replay uses just the CSV files. Run python llm/analyze.py from the project root. Each reader processed the same 256 examples. The logits are for the first assistant token with an equal bias on A, B and C. The saved values are normalized over these three candidates, with no temperature fitting. Each prompt has three demonstrations and a SHA-256 checksum.

The inputs follow the seeded order in text/score.py, positions 64–191 zero-based per dataset, disjoint from the earlier pilot. The full finance sentence and the PubMedQA question plus the final 48 words of the abstract contexts are used. The gold label never enters its own query. The class order for A, B, C is negative, neutral, positive or no, maybe, yes. The demonstration set uses one case per class from the preceding 64. We report full readout comparisons. The conditions differ from the 0.5B pilot in more than size.

## Optional rerun from model weights

Run from the project root. Install requirements.txt, requests and scikit-learn. Use a compatible [llama.cpp b8100](https://github.com/ggml-org/llama.cpp/releases/tag/b8100) server. The reference Windows CPU x64 release zip has SHA-256 5e341b8f855e62ca740b397ed162ccf4e4e1f3a6126415d65a6bc68dc39afc73. Place llama-server.exe and its libraries under cache or pass --server with its path. No model server is exposed beyond loopback.

    python llm/fetch.py
    python llm/baseline.py
    python llm/local_inference.py --n 128
    python llm/analyze.py

The inference script resumes by dataset and order. For a fresh run use a separate clone and move llm/qwen.csv and llm/smol.csv out of the clone first. Repeated floating-point scores may vary by CPU, runtime and backend. The downloader checks both datasets and both GGUF digests. The shipped predictions allow offline reproduction without model downloads. No proprietary API is required.

## Attribution

* [Qwen2.5-1.5B-Instruct, Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9), Qwen Team.
* [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct), Hugging Face, [Q4_K_M conversion by bartowski](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/1f03464768bfcc0319fc50da8ff5fb20b6417ba2).
* [PubMedQA](https://github.com/pubmedqa/pubmedqa), Jin et al., PQA-L. [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), Malo et al., all-agree deduplicated subset. The PhraseBank-derived records are made available under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Sentence text, medical abstracts and model weights are omitted.

accuracy.csv reports unperturbed accuracy, macro F1, balanced accuracy, confusion counts (rows true, columns predicted) and paired percentage point differences against the calibration majority. The supervised control uses sublinear TF–IDF with one- and two-word features and L2 logistic regression (C=4, min_df=2) on the remaining examples. private.csv includes exact randomized response calculations, with differences relative to Qwen. A two-way plurality with random tie breaking selects a random report in expectation. The two-stage selector privately names the lower-entropy reader, then releases a randomized label. Both this selector and the mean-probability curator operate inside a trusted boundary. Only the reported outputs of each individual policy would be protected. The pointwise intervals are descriptive.
