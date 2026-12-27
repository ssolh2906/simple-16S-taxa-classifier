# alpha_tuning: v0 pilot re-run with tuned Laplace smoothing

The v0 notebooks (`notes/07`–`09`) used `MultinomialNB(alpha=1.0)` everywhere and tuned only the family scale `C`. This folder re-runs the same comparison with `alpha` tuned on the validation split. It uses the **same split and the same 8-mer features** (`data/processed/` from `notes/05`–`06`) and does not modify `src/` or the notebooks.

## Results

| Model | Val genus | Test genus | Test family |
|---|---|---|---|
| Flat NB, α=1 (v0) | 76.16% | 81.34% | 97.44% |
| Hierarchical NB, α=1, C=50 (v0) | 76.31% | 81.36% | 98.18% |
| **Flat NB, α=0.01** | 95.73% | **95.51%** | 99.29% |
| **Hierarchical NB, α=0.003, C=none** | 95.73% | **95.29%** | 99.30% |

On test, the tuned hierarchical model is 0.22 pp below the tuned flat model (bootstrap 95% CI [−0.32, −0.13]; McNemar p = 1.5e-5). Configurations were fixed on validation before the test split was used. This is the second use of the test split; the first was `notes/09`.

![alpha grid](results/fig_alpha_grid.png)

## Files

- `scripts/grid_gpu.py`, `scripts/fastnb.py`: an exact re-implementation of `MultinomialNB`. Per-class k-mer counts are computed once; each α or C only re-normalizes. The 5-fold OOF counts are the total minus the held-out fold. Scoring runs on the GPU in float64. The full grid takes about 2 minutes on an RTX 5090.
- `scripts/val_grid.py`, `scripts/test_eval.py`: plain sklearn versions, about 7 minutes per fit. They serve as the reference: `results/val_grid.log` holds the sklearn cells that the GPU run reproduces exactly.
- `scripts/plot_alpha_grid.py`: draws the figure.
- `scripts/paths.py`: resolves `data/processed` and `src/` from the repo root.
- `results/`: grid CSVs, the test JSON, logs and the figure.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install numpy scipy scikit-learn matplotlib
.\.venv\Scripts\python.exe alpha_tuning\scripts\grid_gpu.py verify   # compares against sklearn on a subsample
.\.venv\Scripts\python.exe alpha_tuning\scripts\grid_gpu.py val
.\.venv\Scripts\python.exe alpha_tuning\scripts\grid_gpu.py test --flat-alpha 0.01 --hier-alpha 0.003 --hier-scale none
.\.venv\Scripts\python.exe alpha_tuning\scripts\plot_alpha_grid.py
```

Run these from the repo root after `notes/04`–`06` have produced `data/processed/`.
