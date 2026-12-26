# Frozen scheduling policies on four new sites

This experiment transfers the [original scheduling policy](../scheduling/transcripts.csv) by site position and calendar quarter. New York, Chicago, Seattle and Miami are mapped to Boston, Atlanta, Portland (Oregon) and Houston, respectively. Only the source 1960–94 split was used for fitting. The new 4,662 historical pairs remain unused. There are 5,467 complete test pairs in 1995–2024. Dates can overlap the source experiment. We make no claim of independent weather samples across regions.

## Offline analysis

Run these commands from the repository root in a working copy.

~~~sh
python transfer/evaluate.py
python transfer/sensitivity.py
python transfer/verify.py
~~~

The first two commands regenerate results. The verifier independently checks the source policy decisions, hashes, path probabilities, readouts, expected losses, annual means and paired tests. It does not establish a model's identity. The sensitivity analysis uses the same years across readers for exploratory paired comparisons of policy changes.

## Evidence and predictions

[NOAA GHCN-Daily](https://doi.org/10.7289/V5D21VHZ) station IDs, source links and digests are in [sources.json](sources.json). Daily precipitation is recorded in tenths of a millimeter. The script takes nonoverlapping date pairs from January 1 within each year, excluding missing or quality-flagged values. Run `python transfer/derive.py` to check a current NOAA download against the frozen pairs. Daily sources change. Use --replace only in a new working copy to study data revisions.

Each data point has four local notes. For each site, convert its two amounts into bins 0, 1–9, 10–39 or at least 40. The last two bins indicate a block. Each note contains only its own two observations and a site name. Tuesday and Wednesday stand for the two slots regardless of actual weekday. Portland lists them in reverse order. See [read.py](read.py) for all phrases, public demonstrations, chat wrappers and SHA-256 pinned model revisions. The parser decodes the synthetic notes perfectly by construction.

For each checkpoint we scored every one of the 4 × 4 × 4 distinct notes once, using a fresh prompt and reusing the common prefix on one local server. Every type occurred in the held-out data. There are 192 scored prompts across three checkpoints. The number of date pairs measures evaluation coverage. It does not count independent model calls. The same checkpoint serves all four roles within a comparison. These are context-separated readers on a shared machine. The coordinator sees randomized replies in the simulated protocol. The model never sees other sites' evidence, the policy or gold labels. Local predictions and public observations are released for study. The privacy analysis applies to a single modeled transcript and excludes the research logs and the inference host.

## Optional inference

Use [llama.cpp b8100](https://github.com/ggml-org/llama.cpp/releases/tag/b8100) as in the [earlier study](../llm/README.md), with the server and libraries in cache. Use a separate checkout without small.csv, qwen.csv or phi.csv for fresh scoring. The script resumes existing prompts. Check each upstream license before downloading.

~~~sh
python transfer/read.py --server cache/llama-server.exe --cache cache --fetch --model all
~~~

On Linux use the corresponding server path. The Q4_K_M checkpoints are [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), [Qwen2.5-3B-Instruct](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF) and [Phi-3.5-mini-instruct](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF). We used two CPU threads, a 512-token context, seed 70021, unit temperature, equal +50 bias on A–D and the argmax of the four normalized first-token probabilities. A–D encode 00, 01, 10, 11 with 1 denoting blocked. Reruns can vary with software and hardware. No weights are included.

The policy can ask once per site about the first day, second day or both. We integrate over all possible response sequences at the same path cap. Lower regret is better. B=8 is the focal comparison in the [internal design](../desks/design.md). Paired intervals cluster by the first date's calendar year and use 29 degrees of freedom. The 12 sequential-minus-fixed tests for the two larger checkpoints across six budgets use Holm adjustment. Parser, 1.5B, pilot and reader-versus-parser tests are diagnostic. See [results](results.csv), [site accuracy](readers.csv), [annual scores](annual.csv) and [reader cost](vs_parser.csv).
