# Error bars on multilingual evals: replication and extension of Miller (2024)

Replicates the clustered-standard-error result of Miller (2024), *Adding Error Bars to Evals* (arXiv:2411.00640), on MGSM with open models, and extends it with (1) a clustered version of Wang's (2026) prediction/data noise decomposition, (2) a real-data coverage test of interval methods with few problems (Bowyer et al., ICML 2025), and (3) a prompt-wording sensitivity check.

## Folder layout

```
code/
├── README.md               this file
├── fetch_data.py           downloads MGSM (11 languages x 250 problems) into ./mgsm/
├── notebooks/
│   ├── mgsm_error_bars.ipynb    replication + first extensions (run first)
│   └── extension_noises.ipynb   noise decomposition, coverage, systematic check (run second)
├── src/
│   ├── gen_mgsm.py         runs a Hugging Face model on MGSM; one CSV row per sampled answer; resumable
│   ├── evalstats.py        naive / clustered / paired standard errors (Miller Eqs. 1, 4, 7, 8), bootstrap
│   ├── extensions.py       design effect vs languages, per-language gaps with Holm correction, power
│   ├── noise_decomp.py     Wang (2026) prediction/data decomposition, plus clustered data noise
│   ├── coverage.py         coverage of 5 interval methods on real data with G problems
│   └── paper_checks.py     re-derives every worked number in Miller (2024) by arithmetic and simulation
├── results/                CSVs (one row per answer) and JSON summaries from the runs
└── figures/                plots produced by the notebooks
```

## How to run

Model inference needs a GPU. Everything was run on a **free Kaggle notebook (GPU T4 x2)**. The statistics run on CPU.

1. **Data.** Run `python fetch_data.py`, or on Kaggle attach the files in `mgsm/` as a dataset (the notebooks find them under `/kaggle/input/` automatically and fall back to GitHub).
2. **Replication.** Upload `notebooks/mgsm_error_bars.ipynb` to Kaggle. Settings: Accelerator = GPU T4 x2, Internet = On. Run All.
   - Section 2 is a 3-minute smoke test; check the parsed answers before trusting the full run.
   - Section 3 runs Qwen2.5-1.5B-Instruct (K=2 samples/question) and Qwen2.5-3B-Instruct (K=1), one per GPU, ~35 min. Resumable.
   - Outputs: `results_A.csv`, `results_B.csv`, `summary.json`, figures.
3. **Extension.** Upload `notebooks/extension_noises.ipynb`. Attach the MGSM dataset and a dataset containing `results_A.csv` from step 2. Run All.
   - Runs Qwen2.5-3B (K=2), Phi-3.5-mini-instruct (K=2) and Qwen2.5-1.5B with a reworded prompt (K=1), ~60–75 min.
   - Set `RUN_C = False` or `RUN_SYSTEMATIC = False` in the first cell to shorten it.
   - Outputs: `results_B2.csv`, `results_C.csv`, `results_A_alt.csv`, `summary_extension.json`, figures.
4. **Arithmetic checks (CPU only, ~2 s).** `python src/paper_checks.py`

To run the statistics locally on saved results, put `src/` on the Python path and load the CSVs from `results/`.

## Data format

Each results CSV has one row per sampled answer:
`model, question_id, lang, k, gold, pred, correct, n_tokens, truncated`.
`question_id` (0–249) is the same problem in every language, so it is the cluster. Every `*_raw.jsonl` file stores the full model text for auditing the answer parser.

## Choices that affect results

- Prompt: English system prompt asking for step-by-step reasoning and a final `Answer: <number>` line; questions in their own language.
- Sampling: each model's own default temperature/top-p (Miller Sec. 3.3 advises against lowering temperature). Max 512 new tokens; truncated answers count as wrong.
- Answer parsing: last `Answer: N`, otherwise the last number in the output. Unparseable = wrong.
- Main analyses use the paper's setup: 10 non-English languages, 2,500 questions, 250 clusters.
- Random seed 0 throughout.
