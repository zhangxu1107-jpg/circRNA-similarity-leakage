# circRNA-similarity-leakage

Code, fold assignments, processed data and result files for:

> **When similarity matrices leak test associations: reassessing circRNA–disease association prediction benchmarks.**
> Zhang X, Ye L, Wu b, Sang p. *Briefings in Bioinformatics* (submitted).

The study audits the evaluation protocol of GraphCDA (Dai et al., *Brief Bioinform* 2022;23:bbac379) and of a KATZHCDA variant on six circRNA–disease benchmarks. It shows that similarity matrices computed from the full association matrix give models access to the held-out associations under random cross-validation.

## What is in this repository

| Folder | Contents |
|---|---|
| `code/` | All analysis scripts (see below) |
| `data/processed/` | Association matrices (`c_d.csv`) with circRNA and disease names for the five benchmarks built from GraphCDA's raw files: `all_species/` (main analysis) and `human_only/` (sensitivity analysis). `build_summary.csv` gives the counts in Table 1 |
| `folds/` | Negative samples and 5-fold assignments for all six benchmarks, seeds 1–5 (`c`, `d` are 1-based indices; `y` = 1 for a known association; `fold` = 1–5) |
| `results/` | Per-fold metrics and predictions for every analysis in the paper |
| `figures/` | Figures 1–4 (PDF and PNG) and Supplementary Table S1 |

GraphCDA's own code and data are **not** redistributed here. Obtain them from the official repository, commit `db5f01c` (11 October 2024).

## Requirements

GraphCDA runs used Python 3.10, PyTorch 2.0.1 (CPU) and PyTorch Geometric 2.3.1. All other scripts need only NumPy, pandas, SciPy, scikit-learn, openpyxl and Matplotlib. See `requirements.txt`.

## Scripts and the results they produce

The GraphCDA scripts import the official GraphCDA modules unchanged. Copy them into `GraphCDA-main/code/` and run them from there. Only three run-time changes are applied: `.cuda()` is disabled on CPU-only machines; `nn.Conv1d` is mapped to `nn.Conv2d`, because the original layer has a two-dimensional kernel that PyTorch 2.x rejects (weights and computation are unchanged); and the random forest gets a fixed random state.

| Script | Purpose | Paper | Results folder |
|---|---|---|---|
| `graphcda_ladder.py` | GraphCDA under the original, leaky, clean and label-free protocols (identical negatives and folds); writes the fold files | Tables 2 and 4, Figure 3 | `graphcda_CircR2Disease/`, `graphcda_other/` |
| `graphcda_negatives.py` | Negative-sampling ablation (random 1:1, degree-matched 1:1, random 1:5, permuted labels) | Table 3, Figure 2 | `negatives/` |
| `graphcda_rankall_case.py` | Ranking against all unobserved pairs (`--mode rankall`) and de novo case studies (`--mode case`) | Tables 6 and 7, Figure 4 | `rankall/`, `case_studies/` |
| `build_other_datasets.py` | Builds the five other benchmarks from GraphCDA's raw Excel files (`--human` for human records only) | Table 1 | `data/processed/` |
| `run_other.sh` | Runs the build and GraphCDA on the other benchmarks | Table 4 | `graphcda_other/` |
| `baselines_other.py` | Random, disease popularity, circRNA popularity and nearest-neighbour baselines on the GraphCDA folds | Tables 2 and 4, Table S1 | `baselines/`, `baselines_human/` |
| `rankall_baselines.py` | The same baselines in the rank-all setting | Table 6 | `rankall/rankall_baselines.csv` |
| `katzhcda_audit.py` | KATZHCDA variant (k = 2, γ = 0.01), full-matrix vs per-fold similarities | Table 5, Figure 3 | `katzhcda/` |
| `make_figures.py` | Draws Figures 1–4 from the result files | Figures 1–4 | `figures/` |

### Example commands

```bash
# inside GraphCDA-main/code/, after copying the scripts there
python graphcda_ladder.py --seeds 1 --epochs 5            # quick check (a few minutes)
python graphcda_ladder.py --seeds 1,2,3,4,5               # CircR2Disease, all four protocols, 400 epochs
python graphcda_negatives.py --seeds 1,2,3,4,5
python graphcda_rankall_case.py --mode rankall --seeds 1,2,3
python graphcda_rankall_case.py --mode case --seeds 1,2,3 --diseases "Gastric cancer,Breast cancer"
bash run_other.sh build                                   # five other benchmarks
bash run_other.sh run 1                                   # GraphCDA on them, seed 1

# anywhere; paths are arguments
python baselines_other.py <built dir> <out dir> [folds dir]
python rankall_baselines.py GraphCDA-main/datasets folds results/rankall/rankall_baselines.csv
python katzhcda_audit.py GraphCDA-main/datasets folds data/processed/all_species folds results/katzhcda

# from the repository root
GRAPHCDA_DATA=../GraphCDA-main/datasets python code/make_figures.py
```

GraphCDA was not run on circFunBase and circR2Disease v2.0 because of the CPU cost (about 9 h per fold at 400 epochs). For these two datasets the repository provides the baselines and the KATZHCDA variant only.

Runs on different machines or thread settings can differ in the third decimal place, because of non-deterministic CPU computation in PyTorch.

## Result files

- `metrics_<dataset>_<protocol>_seed<k>.csv`: one row per fold, with AUROC, AUPR, accuracy, precision, sensitivity, F1, MCC and the share of held-out positives whose circRNA is unseen in training.
- `preds_<dataset>_<protocol>_seed<k>.csv`: the predicted probability of every test pair.
- `case_studies/run1_3diseases`, `run2` and `run3` hold the three batches of de novo case studies (18 diseases with at least 10 associations, seeds 1–3).

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`). The licence covers only the files in this repository, not GraphCDA or the source databases.

## Contact

Sang P, peijun.sang@uwaterloo.ca
