# MMFL Research Readiness Audit

## Verdict

**Promising but requires substantial validation.**

The software artifacts are internally reproducible: all ten supplied checkpoints strict-load, complete finite full-cohort forwards, and exactly reproduce stored fold accuracy/AUC under reconstructed deterministic splits. This is meaningful engineering and experiment-artifact evidence. It is not enough to support strong claims of unbiased generalization, component contribution, external validity, or clinical new-patient prediction.

## 1. What was audited

Reviewed source: `Model/models.py`, `Model/layers.py`, `Model/mamba_compat.py`, `utils.py`, `main.py`, `main_Parameters.py`, `Loss/loss_fn.py`, all application backend/frontend files, tests, dataset artifacts, all ten checkpoints and result JSON. Executed evidence is in `TEST_EVIDENCE.md`, checkpoint rows in `CHECKPOINT_VALIDATION_RESULTS.csv`, and full experiment observations in `EXPERIMENT_RESULTS.md`.

## 2. Architecture and tensor-shape verification

| Operation | Input | Output | Verified implementation |
|---|---|---|---|
| Processed features | `N x 193` | five groups | 138/3/36/9/7 column positions from `.npy` dictionary |
| Five linear encoders | `N x d_m` | each `N x 32` | `MultimodalStateSpaceNetworks.layers_list` |
| Stack modality embeddings | five `N x 32` | `N x 5 x 32` | modality axis is sequence axis |
| Mamba 1 / Mamba 2 | `N x 5 x 32` | `N x 5 x 32` | second output plus first block residual |
| M-GSL | `N x 5 x 32` | `5 x N x N` | raw-dimension projection, normalized cosine, learned symmetric W, sigmoid |
| M-GF | `5 x N x N` | `N x N` | softmax modality weights and S/Theta gates |
| Decoder | `N x 5 x 32` | `N x 32` | LayerNorm/dropout/LeakyReLU, flatten to 160, linear 160->32 |
| Chebyshev GCN layer 1 | `N x 32`, `N x N` | `N x 32` | scaled normalized-Laplacian GSO |
| Chebyshev GCN layer 2 | `N x 32`, `N x N` | `N x 3` | logits for AD/CN/SMCI |

For the reference graph, N=988; an API request appends a row and uses N=989. The Mamba sequence dimension is **five modality slots**, not visits or longitudinal time.

The guide `MMFL_COMPLETE_TECHNICAL_AND_RESEARCH_GUIDE.md` is materially consistent with source after clarifying the Chebyshev implementation: `K=1` stacks `[X, GSO@X]`, while a one-slice weight broadcasts in `einsum`. This should be presented as its actual code-level computation, not as a standard independently validated Chebyshev configuration.

## 3. Dataset/preprocessing audit

The source CSV contains 1,033 rows, 193 float features and one label. Selecting labels 1, 2 and 3 gives 988 nodes with AD/CN/SMCI source counts 170/328/490, remapped to 0/1/2. The data has no missing, NaN or infinite feature cells and no duplicate feature rows. One duplicate-valued feature-column pair exists; see evidence.

`utils.py:get_data` filters labels, remaps them, applies a full-row seed-0 shuffle, constructs five modality KNN graphs using all retained rows, then creates 10 stratified masks. It does not fit preprocessing. Because neither raw data pipeline nor fitted preprocessing objects are supplied, whether standardization/imputation/feature selection were learned globally cannot be established. This is an evidence gap, not a proven leakage claim.

## 4. Training and cross-validation audit

Training uses ten stratified folds, seed 0, Adam (0.01), weight decay 0.0009, 500 epochs, cosine annealing (`T_max=100`, `eta_min=0.0001`), weighted cross entropy, dropout 0.6 and gradient clipping 1.8. Graphs are constructed before folds from all 988 feature rows. This is transductive feature access: test-node features and their graph relationships are present in forward passes, while loss is applied only to training labels. It is not automatically label leakage because test labels are not passed to loss, but it changes the question being evaluated from inductive unseen-node prediction to transductive semi-supervised classification.

The serious methodological issue is in `main.py` lines 363-403: every epoch evaluates `test_mask`; `Test_ACC` selects `Best_model_state`. Consequently the reported test metrics are selected from 500 repeated looks at each test fold. The ten-fold means are reproducible, but they are not clean unbiased held-out estimates. Use train/validation selection inside every outer fold, then evaluate once on the outer test fold.

`utils.py:get_auc` passes raw logits to sklearn's multiclass ROC-AUC. That is the exact reproducible convention, but it should be specified in the paper; report the averaging/multiclass handling explicitly and add class-wise metrics.

## 5. Checkpoint validation and metric reproduction

All ten checkpoints passed `strict=True`, finite `[988,3]` logits and finite `[5,988,988]` learned adjacency. Their CPU forward times were 0.3898-0.4580 seconds. Every checkpoint's reconstructed test accuracy and AUC exactly match stored metadata. This validates the result artifacts and deterministic reconstruction; details are in `CHECKPOINT_VALIDATION_RESULTS.csv`.

It does not prove that checkpoint predictions on all 988 rows are independent test predictions. A fold model is trained with the full graph and selected using that fold's test labels/accuracy. Exact masks can be reconstructed from code, but were not separately serialized in checkpoints; they depend on current data ordering, seed and scikit-learn split behavior.

## 6. Mamba compatibility and hardware

The portable Mamba strict-loads fold-01 Mamba weights, completes CPU forward and backward, and has finite output/gradients. It replaces fused CUDA/Triton kernels with standard PyTorch operations. In this audit environment MPS and CUDA were unavailable, so no current MPS measurement was made. Official `mamba_ssm` comparison was unavailable. Therefore exact numerical equivalence to original Mamba remains unverified.

The dense per-modality adjacency/W matrices and M-GF S matrix scale as O(N^2) memory/compute. The model is manageable at 988 nodes but does not have a demonstrated scalable or inductive graph design.

## 7. New-patient and web application audit

The backend accepts a dictionary of all 193 exact processed feature names. It orders values by source schema, checks required keys and finite values, appends one row to the seed-shuffled 988-row reference cohort, rebuilds five KNN graphs, extends node-sized M-GSL/M-GF checkpoint tensors, strict-loads fold 01, forwards 989 nodes, and returns last-node softmax.

The added M-GSL W values follow the original 0.9/0.1 graph prior; added S values are zero; added Theta is -5. These values are deterministic initialization, **not trained, learned or inferred from external supervision**. This is accurately called reference-graph extension, not validated inductive inference. The public API accepts one row only, uses fold 01 only, and has no ensemble.

API tests passed valid, repeatability, missing-key, wrong-key, NaN/Infinity and non-numeric checks. Unknown extra keys are silently ignored. A very large finite value triggers HTTP 500. Privacy/storage: source has no explicit request-data logging or persistent storage, but deployment logging and transport/security configuration are absent; a production health-data deployment would require threat modelling, authentication, HTTPS, audit controls and data-retention policy.

## 8. Bugs and implementation issues

| Priority | Finding | Evidence | Impact |
|---|---|---|---|
| High | Test fold selects best epoch | `main.py:363-403` | Optimistically biased reported CV metrics |
| High | New-row graph tensors are untrained deterministic extensions | `service.py:35-73` | API prediction not validated as inductive/unseen-patient inference |
| High | Very large finite API input causes unhandled 500 | `service.py:104-115`; API test | Reliability and safe input handling issue |
| Medium | Unknown extra fields silently ignored | `service.py:100-106`; API test | Can hide schema/client errors |
| Medium | Original preprocessing artifacts absent | dataset/repository inventory | Cannot establish leakage-free, reproducible raw-data pipeline |
| Medium | Chebyshev K=1 broadcasts one coefficient over two terms | `layers.py:73-105` | Nonstandard operation must be justified/tested |
| Low | One pair of feature columns duplicates values | dataset audit | Potential preprocessing/data-quality issue |
| Low | `main_Parameters.py` seeks task-specific files not present, unlike `main.py` | `main_Parameters.py:54-73` | Auxiliary script fails without those absent files |

## 9. Contribution and novelty assessment

The actual contribution is an integration of modality-specific tabular encoders, Mamba over five modality tokens, learned per-modality patient graphs, learned graph fusion and Chebyshev graph classification, plus a prototype web layer. That integration can be a defensible B.Tech implementation contribution if rigorously evaluated.

Novelty is currently unsupported: no ablation shows that Mamba, M-GSL or M-GF improves results; no baseline comparison is included; no systematic literature comparison establishes a new method; and Mamba's long-sequence efficiency rationale is weakly evidenced for sequence length five. Avoid claims of state of the art, clinical decision support, validated unseen-patient inference, superiority over Transformers/GCNs, or Mamba equivalence.

A credible contribution would require fixed protocol baselines, component ablations, validation-selected nested CV, external validation and a clearly specified graph setting. Foundational component references include [Mamba](https://arxiv.org/abs/2312.00752), [Chebyshev graph convolutions](https://arxiv.org/abs/1606.09375), [GCN](https://arxiv.org/abs/1609.02907), and the [TADPOLE challenge](https://discovery.ucl.ac.uk/id/eprint/10050449/); they do not by themselves establish MMFL novelty.

## 10. Readiness by venue

- **B.Tech final-year project:** viable as a transparent prototype and experimental study if the limitations, reproducibility evidence and action plan are included.
- **Student conference:** not yet ready; at minimum execute fair baselines/ablations and correct the evaluation protocol.
- **Peer-reviewed journal:** not ready; requires strong protocol, external validation, preprocessing provenance, statistical analysis, calibration/fairness and a defensible novelty claim.

## 11. Prioritized conclusion

1. Fix API numerical/error handling and document exact Chebyshev semantics.
2. Rerun a validation-selected, leakage-controlled nested-CV experiment with saved splits and preprocessing artifacts.
3. Perform ablations/baselines and obtain independent-cohort/inductive validation before making scientific or deployment claims.

See `RESEARCH_ACTION_PLAN.md` for difficulty, runtimes and scientific value.
