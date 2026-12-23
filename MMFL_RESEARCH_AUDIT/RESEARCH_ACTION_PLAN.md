# MMFL Research Action Plan

## Priority 1 - Correctness and safety

| Action | Difficulty | Runtime | Retraining | Mac feasible | Scientific value |
|---|---|---:|---:|---:|---|
| Add finite-range/robust exception handling to prediction API; reject unknown keys or report them | Low | hours | No | Yes | Prevents 500s and silent schema mistakes |
| Unit-test Chebyshev `K=1` broadcasted coefficient semantics and document intended equation | Medium | 1 day | No | Yes | Ensures the paper describes the implemented model |
| Verify/fix duplicate-valued feature columns against raw preprocessing provenance | Medium | days | Possibly | Yes | Detects feature-engineering defect |
| Preserve preprocessing recipe, fitted transformations, source data version and subject/visit mapping | High | days-weeks | No initially | Yes | Essential reproducibility |

## Priority 2 - Evaluation reliability

| Action | Difficulty | Runtime | Retraining | Mac feasible | Scientific value |
|---|---|---:|---:|---:|---|
| Replace test-selected epochs with train/validation selection inside each outer fold | High | days per experiment | Yes | Yes, slow | Removes primary selection bias |
| Save exact split subject IDs/masks, seeds, package versions and per-epoch histories | Low | hours | No for future runs | Yes | Makes results auditable |
| Report foldwise accuracy, macro/weighted F1, per-class recall, confusion matrices and AUC definition | Medium | hours after rerun | Yes for defensible final values | Yes | Addresses class imbalance and clinical relevance |
| Refit preprocessing only on training data in each fold | High | depends on raw data | Yes | Yes if raw data available | Tests preprocessing leakage |

## Priority 3 - New-patient validity

| Action | Difficulty | Runtime | Retraining | Mac feasible | Scientific value |
|---|---|---:|---:|---:|---|
| Do not call reference rows unseen patients; label app as prototype | Low | hours | No | Yes | Prevents overclaim |
| Implement/train an inductive graph encoder or a prespecified unseen-node protocol | High | days-weeks | Yes | Small cohort feasible | Validates intended deployment setting |
| Obtain a truly independent ADNI/TADPOLE-compatible cohort with raw preprocessing access | High | weeks/months | No initially | Data dependent | Essential external validity |
| Measure calibration, sensitivity/specificity and subgroup performance | High | days | Yes / external data | Yes | Required before clinical claims |

## Priority 4 - Ablations and baselines

Run full MMFL, no-Mamba, fixed-graph/no-M-GSL, uniform-fusion/no-M-GF, feature-concatenation MLP, standard GCN, logistic regression, random forest, and gradient boosting under identical nested-CV splits. All changed architectures must be retrained. On 988 rows and 193 features, tabular baselines are minutes; neural nested-CV is likely hours to days on the Mac depending on the number of trials. These are the experiments that can substantiate whether each MMFL component contributes.

## Priority 5 - Literature and paper positioning

Use primary sources for Mamba, Chebyshev convolution, GCN and TADPOLE. Then conduct a systematic Alzheimer's-specific search matching: cohort/version, diagnostic endpoint, patient-level split, modalities, preprocessing, and external validation. Do not compare a transductive cross-validation number against papers using independent subject splits without explaining the protocol difference.

## Recommended paper verdict after this audit

The project is appropriate as a **promising B.Tech system/research prototype**, provided limitations and reproducibility checks are reported candidly. It is **not yet ready** for a strong student conference or journal submission: it lacks validation-selected training, ablations, baseline comparisons, preprocessing provenance, external evaluation, and validated inductive inference. A working dashboard and reproducible stored metrics are engineering evidence, not sufficient scientific validation.
