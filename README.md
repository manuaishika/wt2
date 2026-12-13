# Error bars on multilingual evals: replication and extension of Miller (2024)

Replicates the clustered-standard-error result of Miller (2024), *Adding Error Bars to Evals* (arXiv:2411.00640), on MGSM with open models, and extends it with (1) a clustered version of Wang's (2026) prediction/data noise decomposition, (2) a real-data coverage test of interval methods with few problems (Bowyer et al., ICML 2025), and (3) a prompt-wording sensitivity check.

**Reproduction in one line:** clustered/naive SE ratio 1.78 (Qwen2.5-1.5B) and 1.66 (Qwen2.5-3B) vs 1.88 in the paper; without the two near-floor languages (Swahili, Telugu) the ratios are 1.89 and 1.81. The paper's Section 4.2 example has an arithmetic error (paired variance 1/12, not 1/9).

**Kaggle runs with full outputs:**
- Replication: https://www.kaggle.com/code/aishikamanu/wt20262
- Extension: https://www.kaggle.com/code/aishikamanu/extension

## Files

All files are at the top level.

| File | What it is |
|---|---|
| `mgsm_error_bars.ipynb` | Replication + first extensions (run first) |
| `extension_noises.ipynb` | Noise decomposition, coverage test, prompt check (run second) |
| `gen_mgsm.py` | Runs a Hugging Face model on MGSM; one CSV row per sampled answer; resumable |
| `evalstats.py` | Naive, clustered and paired standard errors (Miller Eqs. 1, 4, 7, 8) |
| `extensions.py` | Design effect vs number of languages, per-language gaps with Holm correction, power |
| `noise_decomp.py` | Wang (2026) prediction/data noise decomposition, plus clustered data noise |
| `coverage.py` | Coverage of 5 interval methods with few problems |
| `paper_checks.py` | Re-derives the worked numbers in Miller (2024); output in `paper_checks_output.txt` |
| `fetch_data.py` | Downloads MGSM (11 languages × 250 problems) into `./mgsm/` |
| `results_A.csv` | Qwen2.5-1.5B-Instruct, K=2 samples per question |
| `results_B.csv` | Qwen2.5-3B-Instruct, K=1 (replication) |
| `results_B2.csv` | Qwen2.5-3B-Instruct, K=2 (extension rerun) |
| `results_A_alt.csv` | Qwen2.5-1.5B-Instruct with the reworded prompt, K=1 |
| `summary.json`, `summary_extension.json` | Result summaries from the two notebooks |
| `smoke_raw.jsonl` | Raw model outputs from the smoke test (answer-parser check) |
| `fig_*.png` | Plots used in the write-up |

The notebooks write their own copies of the `.py` files with `%%writefile`, so each notebook runs on its own on Kaggle.

## How to run

Model inference needs a GPU; everything was run on a free Kaggle notebook (GPU T4 ×2). The statistics run on CPU.

1. **Data.** `python fetch_data.py`, or on Kaggle attach the MGSM `.tsv` files as a dataset (the notebooks look under `/kaggle/input/` first and fall back to GitHub).
2. **Replication.** Upload `mgsm_error_bars.ipynb` to Kaggle. Settings: Accelerator = GPU T4 ×2, Internet = On. Run All. Section 2 is a 3-minute smoke test; check the parsed answers before trusting the full run. The full run (~35 min) is resumable: re-run the cell after a crash.
3. **Extension.** Upload `extension_noises.ipynb`. Attach the MGSM dataset and a dataset containing `results_A.csv`. Set `RUN_C = False` in the first cell: Phi-3.5-mini runs out of memory on a 16 GB T4 at these batch sizes, and the reported results use the Qwen models only. Run All.
4. **CPU-only checks.** `pip install -r requirements.txt`, then `python paper_checks.py`.

## Data format

Each results CSV has one row per sampled answer: `model, question_id, lang, k, gold, pred, correct, n_tokens, truncated`. `question_id` (0–249) is the same problem in every language, so it is the cluster.

## Choices that affect results

- Prompt: English system prompt asking for step-by-step reasoning and a final `Answer: <number>` line; questions in their own language.
- Sampling: each model's default temperature/top-p (Miller Sec. 3.3 advises against lowering temperature). Max 512 new tokens; truncated answers count as wrong.
- Parsing: last `Answer: N`, else the last number. Unparseable answers count as wrong.
- Main analyses use the paper's setup: 10 non-English languages, 2,500 questions, 250 clusters. Seed 0.

## AI declaration
Written with AI assistance (Claude chat and, briefly, Claude Code). Full declaration in the submission folder.
