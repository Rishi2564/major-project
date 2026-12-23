# MMFL Audit: Test Evidence

All commands below were run from the repository root with `/opt/anaconda3/bin/python`. They are included for reproduction; no original dataset, checkpoint, training script, or application source was changed.

## T1 - Environment and artifact inventory (PASS)

```bash
/opt/anaconda3/bin/python -c "import sys, platform, torch; print(sys.version); print(platform.platform()); print(torch.__version__); print(torch.backends.mps.is_available()); print(torch.cuda.is_available())"
```

Result: Python 3.13.5, macOS arm64, PyTorch 2.10.0, MPS false, CUDA false. Fold-01 checkpoint: 23,678,746 bytes; 5,915,269 state-dict scalars.

## T2 - Dataset integrity (PASS WITH FINDING)

```bash
/opt/anaconda3/bin/python - <<'PY'
import numpy as np, pandas as pd
df=pd.read_csv('DATASET/TADPOLE/ADNI_processed_standard_data.csv', low_memory=False)
x=df.iloc[:,:-1]
print(df.shape, df.iloc[:,-1].value_counts().sort_index().to_dict())
print(x.isna().sum().sum(), np.isnan(x.to_numpy(float)).sum(), np.isinf(x.to_numpy(float)).sum())
print(df.duplicated().sum(), x.duplicated().sum(), x.T.duplicated().sum())
PY
```

Result: `(1033, 194)`; labels `{1:170,2:328,3:490,4:45}`; zero null/NaN/Inf; zero duplicate rows; one duplicate-valued feature-column pair. The two identical columns are `PTEDUCAT_[4, 6)` and `AGE_[90.4, 92.4)`.

## T3 - All ten checkpoint forwards (PASS, 10/10)

The script reconstructed `get_data` using AD_CN_SMCI, seed 0, KNN=7 and common-neighbour threshold 2. For each checkpoint it instantiated `MMFL` from stored metadata, used `model.load_state_dict(..., strict=True)`, ran `model.eval()`/`torch.no_grad()`, and checked `torch.isfinite` on logits, probabilities and learned adjacency.

Observed results are in `CHECKPOINT_VALIDATION_RESULTS.csv`: all 10 passed. All had logits `[988,3]`, learned adjacency `[5,988,988]`, and finite output.

## T4 - Reconstructed stored metrics (PASS, 10/10)

```python
test = masks[checkpoint['fold'] - 1][1]
accuracy_score(y[test], logits[test].argmax(1))
roc_auc_score(np.eye(3)[y[test]], logits[test])
```

Each reconstructed accuracy/AUC exactly matched checkpoint `best_accuracy`/`best_auc`. AUC is calculated using raw logits, as in `utils.py:get_auc`; for ROC-AUC, any strictly monotonic class-score transform such as softmax is not generally equivalent in multiclass one-vs-rest, so report the code's actual convention.

## T5 - Portable Mamba forward/backward (PASS)

```python
block = Mamba(d_model=32, d_state=64, d_conv=4, expand=2)
block.load_state_dict(fold_01_mamba_state, strict=True)
x = torch.randn(3, 5, 32, requires_grad=True)
y = block(x); y.square().mean().backward()
```

Result: strict load passed; output `[3,5,32]`, output, input gradient and parameter gradients finite. MPS was unavailable; official CUDA/Triton Mamba comparison was not executable.

## T6 - Existing test suite (PASS)

```bash
/opt/anaconda3/bin/python -m pytest -q MMFL-Application/backend/tests
```

Actual result: `3 passed in 3.04s`.

## T7 - Production frontend build (PASS)

```bash
npm --prefix MMFL-Application/frontend run build
```

Actual result: Vite build succeeded; 15 modules transformed.

## T8 - API validation (9 expected passes, 2 failures/concerns)

FastAPI `TestClient` posted the schema returned by `/api/model-info` to `/api/predict`.

| Case | Expected | Actual |
|---|---|---|
| Valid known reference row | 200 finite result | 200 CN, finite |
| Same row repeated | deterministic result | identical probabilities |
| Different known reference row | 200 finite result | 200 CN, finite |
| Missing one/four features | 422 | 422 |
| Wrong replacement name | 422 | 422 |
| NaN/Infinity JSON tokens | clean reject | 422 |
| Non-numeric string | clean reject | 422 |
| Extra unknown feature | reject or explicit handling | 200; silently ignored |
| `1e30` finite value | clean reject or finite response | HTTP 500 |

No raw patient values are retained in this evidence; all successful rows were already bundled processed dataset rows.

## T9 - Not executed

Full retraining, ablations, baselines, external validation, official Mamba comparison, and MPS execution were not executed for the reasons in `EXPERIMENT_RESULTS.md`.
