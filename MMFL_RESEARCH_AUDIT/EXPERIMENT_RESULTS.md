# MMFL Audit: Executed Experiments

## Environment

The audit execution environment was macOS arm64, Python 3.13.5, PyTorch 2.10.0, NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, and SciPy 1.15.3. `torch.backends.mps.is_available()` was `False` in this environment, and CUDA was unavailable. Therefore all measurements in this report are CPU measurements. The prior MPS observation was not reproduced here and must not be generalized to this environment.

Fold-01 checkpoint size is 23,678,746 bytes and the loaded state dictionary has 5,915,269 scalar parameters. A single float32 5 x 988 x 988 adjacency stack is about 18.6 MiB; this excludes graph-learning tensors, activations, and optimizer state. Dense node-pair tensors make both memory and compute quadratic in cohort size.

## E1. All checkpoint strict-load and full-forward validation

**Command:** the Python command recorded in `TEST_EVIDENCE.md`, using `utils.get_data(... Task='AD_CN_SMCI')`, CPU, `MMFL`, and every `fold_*_best.pth`.

**Result:** all 10 checkpoints loaded with `strict=True`, returned finite logits of shape `[988, 3]` and finite learned adjacencies of shape `[5, 988, 988]`. CPU forward time ranged from 0.3898 to 0.4580 seconds after graph reconstruction. See `CHECKPOINT_VALIDATION_RESULTS.csv`.

This verifies checkpoint/artifact compatibility. It does not independently establish generalization or clinical accuracy.

## E2. Stored cross-validation metric reconstruction

The same deterministic data selection, seed-0 shuffle, and `StratifiedKFold` procedure were reconstructed from `utils.py`. For every fold, the saved checkpoint's test-mask accuracy and multiclass ROC-AUC computed on **logits** exactly equal its checkpoint metadata. The aggregate result JSON also agrees with the stored ten fold values:

- Accuracy mean 0.9058750773, population standard deviation 0.0169526696.
- AUC mean 0.9485751940, population standard deviation 0.0191413190.

This is a strong reproducibility check of the supplied artifacts. It does not remove the selection bias described in the audit: the same test mask is evaluated at every epoch and selects the checkpoint.

Per-fold macro F1 values were 0.8725, 0.9092, 0.9318, 0.8973, 0.8932, 0.8852, 0.9133, 0.8906, 0.9265, and 0.8631. These were calculated in this audit but were not part of the supplied reported results; do not substitute them for a prospectively specified evaluation.

## E3. Portable Mamba compatibility and gradient smoke test

Fold-01 `M_SSNs_Encoder.mamba_1` weights strict-loaded into `Model.mamba_compat.Mamba(d_model=32, d_state=64, d_conv=4, expand=2)`. A CPU input `[3, 5, 32]` completed forward and `mean(square(output)).backward()`. Output, input gradient, and all present parameter gradients were finite.

MPS execution was not tested because MPS was unavailable in the audit Python environment. Official `mamba_ssm` comparison was not executed: its official CUDA/Triton dependency is unavailable here. Loading-compatible parameters and finite behaviour are **not** proof of numerical equivalence to official fused Mamba.

## E4. Data integrity audit

The CSV is 1,033 x 194 (193 float64 features plus label). Label counts are 170/328/490/45 for source labels 1/2/3/4. It contains no null, NaN, or infinite feature values; no duplicate complete rows; and no duplicate feature rows. Column names are unique.

One pair of feature columns has identical values across all 1,033 rows: `PTEDUCAT_[4, 6)` and `AGE_[90.4, 92.4)`. This may be a data-generation coincidence or a preprocessing defect; provenance is absent, so it must be checked against upstream data before being silently removed or interpreted.

The observed value range is -7.9185 to 22.7046. The repository has no raw-data transformation code, fitted imputer, scaler, encoder, or preprocessing parameters. Thus global preprocessing leakage cannot be proved from the supplied artifacts, but neither can it be ruled out.

## E5. Application/API contract tests

Using FastAPI `TestClient`, a processed reference-row payload returned HTTP 200, finite probabilities and `CN`. Repeating the same payload returned identical probabilities. A second reference row also returned HTTP 200 and finite probabilities. These are not unseen-patient tests because both rows are already in the reference graph and were available during transductive training/checkpoint selection.

| Case | Observed result | Assessment |
|---|---|---|
| Missing one/four required features | HTTP 422 | Pass |
| Wrong field name replacing a required feature | HTTP 422 | Pass |
| JSON `NaN` / `Infinity` | HTTP 422 | Pass |
| Non-numeric string | Pydantic HTTP 422 | Pass |
| Unknown extra feature | HTTP 200; silently ignored | Behavioural concern |
| Very large finite value (`1e30`) | HTTP 500 | Fail: uncaught numerical/runtime failure |
| Repeated valid input | Identical probability dictionary | Deterministic for this test |

The endpoint accepts only one new patient per request, so batch insertion/order sensitivity could not be tested through the public API. The frontend and backend agree on the returned schema in the tested path. Existing backend pytest tests passed 3/3, and `npm run build` completed successfully.

## E6. Architecture-specific findings

The documentation's core architecture description matches `Model/models.py`, `Model/layers.py`, `Model/mamba_compat.py`, and `utils.py` with two clarifications:

1. Mamba's sequence is five modality embeddings, not timepoints or a longitudinal patient sequence.
2. Configured Chebyshev `K=1` stacks both `X` and `GSO @ X`, while its weight has leading dimension 1. `torch.einsum('bij,bjk->ik', ...)` broadcasts that weight across both stacked terms and sums them. This is executable and verified, but is a nonstandard, easily misdescribed parameterization. It should be made explicit in a paper and unit tested independently.

## What was not executed

- Full retraining, nested CV, ablations, and baseline training: not started because they require materially different models/retraining and were explicitly out of scope for automatic expensive execution.
- Official `mamba_ssm` numerical comparison: unsupported in this macOS/CPU environment.
- MPS run: unavailable in this Python environment.
- Independent external-cohort evaluation: no independent cohort is supplied.
- Browser interaction re-test: prior browser integration existed, while this audit independently tested the API and production frontend build.

## Feasible ablation and baseline plan (proposed, not executed)

| Experiment | What it tests | Requires retraining | Feasible on current Mac | Suggested protocol |
|---|---|---:|---:|---|
| Full MMFL | Reference architecture | Yes | Yes, likely slow CPU/MPS | Nested CV with validation-selected epoch |
| No Mamba | Value of state-space modality mixer | Yes | Yes | Replace two Mamba blocks with identity or matched MLP; preserve dimensions |
| No M-GSL | Value of learned per-modality edges | Yes | Yes | Use fixed modality KNN graphs |
| No M-GF | Value of learned fusion | Yes | Yes | Uniform average of modality graphs |
| No graph learning | Value of graph components | Yes | Yes | Concatenated 193-feature MLP with matched capacity |
| Conventional GCN | Chebyshev/fusion comparison | Yes | Yes | Fixed fused graph and standard GCN |
| Logistic regression / random forest | Tabular baseline | Yes, but inexpensive | Yes | Train-only preprocessing, nested CV |
| Gradient boosting (e.g. XGBoost if installed) | Strong tabular baseline | Yes | Likely | Same outer folds and metrics |

Fair comparison needs identical outer splits, preprocessing fitted on each training fold only, a validation set (or inner CV) for hyperparameters/epochs, the same primary metric, class-wise metrics, and no reuse of the full-model weights after architecture changes.

For literature positioning, cite original technical sources rather than asserting novelty: [Mamba](https://arxiv.org/abs/2312.00752), [Chebyshev spectral graph convolutions](https://arxiv.org/abs/1606.09375), [GCN](https://arxiv.org/abs/1609.02907), and the [TADPOLE challenge design](https://discovery.ucl.ac.uk/id/eprint/10050449/). These establish component background, not MMFL novelty or an AD-specific performance comparison.
