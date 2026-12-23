# MMFL Complete Technical and Research Guide

## Scope, evidence, and reading rules

**Project:** MMFL - Mamba-Driven Multimodal Graph Learning for Alzheimer's Disease Classification.

This guide documents the repository as inspected on 22 December 2026. It distinguishes three things throughout:

- **Implemented:** behaviour directly traceable to the current source code or stored artifacts.
- **Verified:** behaviour that was actually executed in this workspace.
- **Research interpretation:** a cautious explanation of what the implementation means. It is not a clinical claim.

The delivered web application serves the `AD_CN_SMCI` task only. It is a research prototype, not a diagnostic device. “New patient” below means a submitted processed feature row; it does **not** imply that the application accepts raw hospital records or produces a clinically validated diagnosis.

---

## 1. Project overview

### 1.1 Problem addressed

The project classifies each patient node into one of three diagnostic groups from multimodal ADNI/TADPOLE-derived features:

| Internal class index | Dataset source label | Returned label | Meaning |
|---:|---:|---|---|
| 0 | 1 | AD | Alzheimer's disease |
| 1 | 2 | CN | Cognitively normal |
| 2 | 3 | SMCI | Stable mild cognitive impairment |

`PMCI` means progressive mild cognitive impairment and is source label 4 in the supplied CSV. It is present in the full dataset but excluded from `AD_CN_SMCI`; it is used only by the alternative `SMCI_PMCI` and four-class task selections in `utils.py`.

Alzheimer's classification matters because distinguishing dementia, normal cognition, and prodromal impairment can support research on disease progression and stratification. The implementation does not establish usefulness for an individual patient in clinical practice.

### 1.2 Why multimodality, graphs, and Mamba are used

The supplied data combines five different views of a patient: structural MRI measurements, CSF biomarkers, risk/demographic variables, cognitive measures, and regional MRI averages. A single source may be noisy or incomplete in a real setting; combining views is the intended motivation for multimodal learning. In this repository all retained processed entries are finite and non-missing, so missing-modality robustness is not implemented or measured.

Each patient is also a node in one graph per modality. Edges encode neighbourhood in that modality's feature space, rather than an observed social or biological interaction. Graph learning then adjusts these initial similarities, fuses the five learned graphs, and propagates information between connected patient nodes with a Chebyshev graph convolution.

Mamba is used across the **ordered list of five modality embeddings for one patient**, not across longitudinal visits or time. It is a selective state-space sequence block. Its design has linear sequence scaling in typical implementations and input-dependent state updates. In MMFL it provides cross-modality representation mixing before graph construction. The order is the dictionary insertion order stored in `ADNI_modal_feat_dict.npy`: `UCSFFSX`, `UPENNBIOMK9`, `RISK_FACTOR`, `COGNITIVE_TEST`, `ROI_AVERAGE`. No experiment in this repository tests whether changing that arbitrary modality order changes performance.

Compared with a conventional CNN, the model does not consume images or local pixel grids. Compared with a Transformer, it does not use self-attention in the inspected code. Compared with a fixed GCN, it first learns modality-specific edge weights and graph fusion masks. These are architectural distinctions, not proof of superiority.

### 1.3 Configured output

The model maps a processed patient feature matrix \(X \in \mathbb{R}^{N\times193}\) to class logits \(Z \in \mathbb{R}^{N\times3}\). During original transductive training \(N=988\). The API graph-extends this to \(N=989\) for one submitted row and returns the last row's softmax probabilities and argmax class.

---

## 2. Dataset and preprocessing

### 2.1 Artifacts actually present

| Artifact | Role |
|---|---|
| `DATASET/TADPOLE/ADNI_processed_standard_data.csv` | 1,033 rows x 194 columns: 193 processed features plus final label column |
| `DATASET/TADPOLE/ADNI_modal_feat_dict.npy` | Python dictionary assigning the 193 feature names to five modalities |
| `DATASET/TADPOLE/ADNI_graph.npy` | Present but not read by the inspected training or application path |
| `utils.py:get_data` | CSV loading, task filtering, shuffle, graph construction, tensors and CV masks |

The project names this source “TADPOLE” and uses `ADNI_processed_standard_data.csv`. TADPOLE is an ADNI-oriented data challenge/benchmark context; ADNI is the Alzheimer's Disease Neuroimaging Initiative. This repository contains already processed data, not raw ADNI downloads or a complete provenance/preprocessing pipeline.

### 2.2 Counts and labels

The full CSV has raw label counts `{1: 170, 2: 328, 3: 490, 4: 45}`. `get_data(..., Task="AD_CN_SMCI")` retains source labels `[1, 2, 3]`, yielding 988 patients: AD 170, CN 328, SMCI 490. It remaps them consecutively to `[0, 1, 2]` in exactly that source-label order.

The bundled data itself has zero null numeric feature values and zero non-finite values when inspected. It is called `processed_standard_data`, but neither `utils.py` nor the app fits or applies an imputer/scaler. Therefore the specific original imputation, scaling, one-hot encoding, discretization, or feature engineering procedure is **not recoverable from this repository** and must not be invented for a paper.

### 2.3 Modality schema

| Modality | Features | What the actual names indicate | How it enters MMFL |
|---|---:|---|---|
| `UCSFFSX` | 138 | UCSF FreeSurfer-derived structural MRI variables, with names such as cortical/volume/surface-area measurements | One 138-to-32 linear encoder; a KNN graph from these 138 values |
| `UPENNBIOMK9` | 3 | CSF biomarkers: `ABETA`, `PTAU`, `TAU` | One 3-to-32 encoder; one biomarker KNN graph |
| `RISK_FACTOR` | 36 | Age bins, education bins, marital-status indicators and other risk/demographic/genetic-style processed variables | One 36-to-32 encoder; one risk-factor KNN graph |
| `COGNITIVE_TEST` | 9 | Cognitive scores including RAVLT, MMSE and ADAS13 | One 9-to-32 encoder; one cognitive KNN graph |
| `ROI_AVERAGE` | 7 | Regional MRI averages including entorhinal, ventricles, ICV, hippocampus and fusiform | One 7-to-32 encoder; one ROI KNN graph |

The sum is \(138+3+36+9+7=193\). Exact column-to-modality membership is loaded from `ADNI_modal_feat_dict.npy`, then converted to integer positions by `utils.py:get_data`. The backend preserves CSV column order from the source data and derives the same positions in `MMFL-Application/backend/app/service.py:MMFLInference`.

### 2.4 Implemented preprocessing flow

```mermaid
flowchart LR
    A[Processed ADNI CSV 1033 x 194] --> B[Select labels 1,2,3]
    B --> C[Remap labels: 1->0, 2->1, 3->2]
    C --> D[Seed-0 full-row shuffle and reset index]
    D --> E[988 x 193 feature matrix X]
    E --> F[Feature dictionary: five column groups]
    F --> G[Five modality matrices]
    G --> H[Five KNN adjacency matrices 988 x 988]
    E --> I[StratifiedKFold: ten train/test masks]
```

The shuffle is `Feature_Data.sample(frac=1, random_state=0).reset_index(drop=True)`. It happens before `StratifiedKFold(..., shuffle=True, random_state=0)`. Indexes thereafter represent shuffled-row positions, not original CSV row identifiers. `Feature_Data_index` simply returns the reset range `0..987`; it is not a patient identifier.

---

## 3. Complete MMFL architecture

The top-level class is `Model/models.py:MMFL`. With configured values, its execution is:

```mermaid
flowchart TD
    X[Patient features: N x 193] --> ENC[Five linear encoders]
    ENC --> M1[Mamba-1 block]
    M1 --> M2[Mamba-1 block + residual]
    M2 --> R[N x 5 x 32 modality representations]
    R --> GSL[M-GSL: five learned graphs]
    GSL --> GF[M-GF: fused adjacency]
    R --> P[LayerNorm, Dropout, LeakyReLU]
    P --> D[Flatten 5x32 then decoder to 32]
    D --> C1[Chebyshev graph convolution 32->32]
    GF --> C1
    C1 --> C2[Chebyshev graph convolution 32->3]
    C2 --> Z[N x 3 logits]
```

### 3.1 Modality-specific encoding: `MultimodalStateSpaceNetworks`

`M_SSNs_Encoder` owns five `nn.Linear(len(modality), 32)` layers. For patient \(n\) and modality \(m\), it selects the matching feature columns and computes:

\[
E_{n,m}=W_m X_{n,I_m}+b_m,\qquad E\in\mathbb{R}^{N\times5\times32}.
\]

The linear outputs are stacked at `dim=1`; each patient is the batch dimension, five modalities are the sequence dimension, and 32 is the embedding dimension. There is no modality-name embedding, positional encoding, or feature-level sequence modelling in the inspected code.

### 3.2 Mamba-based sequence modelling

Two blocks are instantiated with `d_model=32`, `d_state=64`, `d_conv=4`, `expand=2`. `expand=2` gives inner channel size \(d_{inner}=64\); automatic `dt_rank=ceil(32/16)=2`. The encoder calculates:

\[
H_1=\mathrm{Mamba}_1(E),\qquad H=\mathrm{Mamba}_2(H_1)+H_1.
\]

Thus the two blocks have sequence length five. Information can flow causally from earlier to later modalities within a block; the residual only bypasses the second block. No reverse-direction Mamba is present.

`Model/mamba_compat.py:Mamba` is the current portable implementation. It preserves the original Mamba-1 checkpoint layout (`in_proj`, depthwise `conv1d`, `x_proj`, `dt_proj`, `A_log`, `D`, `out_proj`) so strict loading works. In simplified notation, it projects an input into data and gate streams, applies a causal depthwise convolution and SiLU, derives input-dependent \(\Delta_t,B_t,C_t\), and performs the reference recurrence:

\[
s_t=e^{\Delta_t A}s_{t-1}+\Delta_t B_t u_t,
\quad y_t=C_t s_t+D\odot u_t,
\quad o_t=\mathrm{outProj}(y_t\odot\mathrm{SiLU}(z_t)).
\]

Here \(A=-\exp(A_{log})\). Accumulation is float32. The implementation deliberately avoids the original CUDA/Triton fused selective-scan kernel and can run on CPU and Apple MPS. Its compatible parameter shape and successful forward pass are verified; numerical equivalence, performance equivalence, and training equivalence against the original `mamba_ssm` kernels were **not** verified and must not be claimed.

### 3.3 Initial modality graphs: `utils.py:feature_to_adj`

For each modality matrix \(X_m\in\mathbb{R}^{N\times d_m}\), scikit-learn `NearestNeighbors` with `n_neighbors=K+1` and `algorithm='ball_tree'` is fit. The configured \(K=7\) means a neighbourhood graph is requested with eight neighbours, then self-edges are removed before filtering. The directed output is symmetrized: an edge exists if either direction selected the other.

For every remaining edge \((i,j)\), the code removes it if its endpoint neighbour sets have fewer than two shared members (`rm_common_neighbors=2`). Finally, it adds identity self-loops. Therefore each graph is an \(N\times N\) binary/dense adjacency \(A_m^{(0)}\), and stacking five makes \(A^{(0)}\in\mathbb{R}^{5\times N\times N}\). The number 7 is a configured hyperparameter; no rationale or tuning record for it is supplied.

### 3.4 M-GSL: `MultimodalGraphStructureLearning`

M-GSL starts from a softened graph prior:

\[
W^{init}_m=0.9A^{(0)}_m+0.1(1-A^{(0)}_m).
\]

It stores each \(W_m\) as a trainable symmetric matrix assembled from a trainable upper triangle and diagonal. The feature representation for modality \(m\), \(H_{:,m,:}\in\mathbb{R}^{N\times32}\), is projected back to that modality's raw dimensionality \(d_m\), L2-normalized, and used for cosine similarity:

\[
Q_m=\mathrm{normalize}(H_{:,m,:}V_m+c_m),\quad
C_m=\mathrm{ReLU}(Q_mQ_m^T).
\]

With `rate=0`, `Tensor_To_0_1` leaves values on the [0,1] scale in the expected cosine range, and the learned graph is:

\[
A_m=\sigma\left(C_m\odot\mathrm{clip}(W_m,0,1)\right).
\]

M-GSL therefore retains a node-pair-specific trainable tensor per modality while using current representation similarity. It returns \(A_L\in\mathbb{R}^{5\times N\times N}\). Note that an entry can be nonzero even when the original adjacency had no edge because the initial non-edge prior is 0.1; it is not a hard sparsity mask.

### 3.5 M-GF: `MultimodalGraphFusion`

M-GF has learned modality logits \(\Pi\in\mathbb{R}^{5}\), a node-pair matrix \(S\in\mathbb{R}^{N\times N}\), and per-node threshold vector \(\Theta\in\mathbb{R}^{N\times1}\). It uses softmax modality weights:

\[
\alpha_m=\frac{e^{\Pi_m}}{\sum_j e^{\Pi_j}},\quad \bar A=\sum_{m=1}^{5}\alpha_m A_m.
\]

It symmetrizes/gates \(S\) as \(G_S=\sigma((S+S^T)/2)\). `Thred_proj` takes sigmoid thresholds, repeats them to a square matrix, keeps the upper triangle, and mirrors it; the upper-triangle node's threshold controls each pair. The fused adjacency is:

\[
A_C=0.6\,\bar A\odot\mathrm{ReLU}(G_S-T_\Theta),\qquad A_C\in\mathbb{R}^{N\times N}.
\]

The code calls this graph fusion; it is not attention over per-patient modality tokens. Critically, `S`, `Theta`, and each `W_m` depend on \(N\), which makes conventional inductive inference non-trivial.

### 3.6 Decoder path

The same \(N\times5\times32\) representation is independently passed through `LayerNorm(32)`, `Dropout(0.6)`, and `LeakyReLU`. It is flattened to \(N\times160\), then `Linear(160,32)`, `LayerNorm(32)`, `LeakyReLU` produces node features \(U\in\mathbb{R}^{N\times32}\). At evaluation, PyTorch dropout is disabled by `model.eval()`.

### 3.7 Configured Chebyshev GCN

`main.py` chooses `GCN_Model="Cheby_GCN"`, hidden dimension 32 and `K=1`. `Cheb_GCN.torch_compute_gso` computes a symmetric-normalized Laplacian:

\[
L=I-D^{-1/2}A_CD^{-1/2},\quad
\tilde L=(2/|\lambda_{max}(L)|)L-I.
\]

Infinite inverse degrees become zero and NaNs in the Laplacian are replaced by zero. Each `ChebGraphConv` with `K=1` stacks \([X,\tilde L X]\): despite its `K` name, the code's branch includes both zeroth and first-order terms when `K==1`. Weight shape is `(1, in_features, out_features)`, while the stacked feature shape is `(2,N,in_features)`. In PyTorch's `einsum('bij,bjk->ik', feature, weight)`, the size-one leading dimension broadcasts; both stacked terms therefore use the same weight slice and are summed. This is a nonstandard and easy-to-misread parameterization, so it should be described exactly and independently reviewed. Do not describe a higher-order \(K=3\) Chebyshev filter: the checkpoint metadata and `main.py` configure `K=1`.

The intended two layers are 32 -> 32, ReLU/dropout, then 32 -> 3 logits. The standard `GCN` class exists but is not the configured option.

### 3.8 Output, loss, and decision

For each node the model returns three unnormalized logits. Training uses `nn.CrossEntropyLoss(weight=label_weight)` only on `train_mask`; `Loss/loss_fn.py` adds no graph regularizer. Inference uses `softmax(logits[-1], dim=0)` for the appended node, then `argmax` and fixed API mapping `['AD','CN','SMCI']`.

---

## 4. Training and evaluation

### 4.1 Workflow and hyperparameters

`main.py` is the training entry point. Default CLI values are `--dataset TADPOLE --task AD_CN_SMCI --knn 7`.

| Setting | Actual value |
|---|---:|
| Random seed | 0 |
| Folds | 10 stratified folds |
| Epochs per fold | 500 |
| Optimizer | Adam |
| Initial learning rate | 0.01 |
| Weight decay | 0.0009 |
| Scheduler | CosineAnnealingLR, `T_max=100`, `eta_min=0.0001` |
| Embedding / hidden | 32 / 32 |
| Dropout | 0.6 |
| Gradient clipping | L2 norm 1.8 |
| KNN / common neighbours | 7 / 2 |
| Graph convolution | `Cheby_GCN`, `K=1` |

Each fold constructs a fresh full-graph model, computes a forward pass over all 988 nodes, applies cross entropy only to its train-mask rows, backpropagates, clips gradients, and steps Adam. It evaluates the full graph after every epoch and obtains metrics only on the test mask. `get_auc` calls `sklearn.metrics.roc_auc_score` with one-hot labels and raw logits; logits are not converted to softmax first.

### 4.2 Model selection and meaning of results

The best checkpoint in each fold is chosen by **highest test accuracy** observed during the 500 epochs. The matching test AUC from that epoch is saved. Thus the code uses the test fold repeatedly for early model selection. It does not create a separate validation split. This can make the saved fold performance optimistically biased; results should be described as the repository's monitored cross-validation results, not an untouched final test estimate.

At completion, `main.py` averages best accuracy and best AUC across folds, calculates population standard deviations (`np.std` default), then writes a random ten-character JSON filename under `RESULT/TADPOLE/AD_CN_SMCI/`.

Training fits parameters using labels; validation is not separately implemented; test masks both monitor every epoch and select the best epoch. Inference uses a saved model without gradient updates, but the app's graph-extension procedure differs from the original transductive held-out-node context.

---

## 5. Trained checkpoints

`RESULT/TADPOLE/AD_CN_SMCI/Model_Weights/` contains `fold_01_best.pth` through `fold_10_best.pth`, one retained state per cross-validation split. Checkpoints package `model_state_dict` and metadata including fold, best epoch, best accuracy/AUC, class count, input channels, modality count, hidden size, embedding size, dropout, KNN, graph type and `K`. All inspected metadata share 3 classes, 193 inputs, 5 modalities, hidden/embedding 32, dropout 0.6, KNN 7, `Cheby_GCN`, and `K=1`.

The application intentionally uses only `fold_01_best.pth`; it neither averages logits nor votes across ten folds. Combining these overlapping transductive folds would be an unvalidated ensemble.

### 5.1 Verified execution facts

- `fold_01_best.pth` loaded with `strict=True` after portable Mamba parameter replacement.
- The selected, shuffled reference cohort has 988 nodes.
- A complete model forward path was observed on Apple M4 using PyTorch MPS, with CPU fallback for the unsupported eigenvalue operation.
- The observed output tensor was `[988, 3]`; logits/probabilities were finite.
- The observed inference took about 1.74 seconds.

These checks establish artifact compatibility and numerical finiteness for that run. They do **not** independently reproduce reported accuracy, validate all ten checkpoints, prove Mamba kernel equivalence, or establish clinical performance.

---

## 6. New-patient prediction pipeline

### 6.1 Exact implementation

The frontend obtains its schema from `GET /api/model-info`, renders all 193 exact feature names grouped by modalities, and accepts either manual numeric values or a one-row exact-header CSV. The CSV parser handles quoted headers, which is necessary for names such as `AGE_[88.4, 90.4)`. The browser submits `{"features": {"exact column name": number}}` to `POST /api/predict`.

`PatientPayload` accepts `dict[str, float | None]`. `MMFLInference.predict` rejects absent/`None` values and rejects non-finite values. There is no raw clinical-field mapping, automatic standardization, imputation, unit conversion, or raw-data preprocessing. Inputs must already match the bundled processed feature schema and ordering.

### 6.2 Reference-graph extension

The implementation is in `MMFL-Application/backend/app/service.py`.

1. Constructor reads the source CSV, removes label 4, and repeats the same seed-0 shuffle used by `get_data`; `reference_x` is therefore 988 x 193.
2. The submitted row is ordered explicitly by source feature names and vertically appended: \(X'\in\mathbb{R}^{989\times193}\).
3. For each modality it re-runs `feature_to_adj(X'[:, I_m], 7, 2)`, producing adjacency \(5\times989\times989\). The reference graph is consequently dynamically rebuilt rather than cached/static.
4. It constructs a 989-node MMFL model and loads `fold_01` after extending its node-shaped state tensors:
   - Each M-GSL `Ws_Parameter` is initialized from the new graph's same 0.9/0.1 prior, then its original 988x988 block is overwritten with checkpoint values.
   - `M_GF.S` becomes zero 989x989 with the original block retained.
   - `M_GF.Theta` becomes 989x1, retaining original values and setting the new entry to -5.
5. It loads this extended state with `strict=True`, evaluates all 989 nodes, applies softmax only to the appended node's 3 logits, and returns AD/CN/SMCI probabilities.

The trained reusable weights are not retrained. The inserted row/column portions of graph-specific tensors are deterministic but untrained. This is an architecture-preserving **reference-graph extension**, not an inductively trained new-patient classifier and not equivalent to the reported CV evaluation. It also means a prediction can depend on the bundled cohort, graph construction, and selected fold.

```mermaid
sequenceDiagram
    participant U as User/browser
    participant F as React/Vite frontend
    participant A as FastAPI API
    participant S as MMFLInference
    participant M as fold_01 MMFL
    U->>F: Form values or one-row CSV
    F->>A: POST /api/predict {features: 193 values}
    A->>S: validate payload
    S->>S: append row to 988-row reference
    S->>S: rebuild 5 KNN graphs (989 nodes)
    S->>S: extend node-sized checkpoint tensors
    S->>M: strict-load and forward 989 x 193
    M-->>S: 989 x 3 logits
    S-->>A: last-node softmax + warning
    A-->>F: JSON result
    F-->>U: label, probability bars, limitation warning
```

### 6.3 Example response and errors

```json
{
  "predicted_class": "CN",
  "probabilities": {"AD": 0.00001, "CN": 0.999989, "SMCI": 0.000001},
  "model": "MMFL",
  "classification_task": "AD_CN_SMCI",
  "checkpoint": "fold_01_best.pth",
  "inference_method": "single-fold reference-graph extension",
  "warning": "Research-use-only out-of-sample graph extension; not equivalent to reported transductive cross-validation."
}
```

Missing values produce HTTP 422; model-loading/runtime failures produce HTTP 503. Frontend fetch or API errors appear as an on-page error message; loading disables the submit control. The local demo CSV was generated from one selected research row without its label and produced CN, matching its source label 2. That is an integration check, not independent validation.

---

## 7. Web application architecture

### 7.1 Frontend

`MMFL-Application/frontend/src/main.jsx` is a React single-page application built with Vite. It has Overview, New prediction, and About views rather than router-defined pages. It fetches `/api/model-info` on mount, uses the returned schema to build grouped required numeric inputs, parses a two-line one-row CSV, and sends JSON. `Result` renders percentage bars. `style.css` controls presentation.

Vite development proxy configuration (`vite.config.mjs`) forwards `/api` to `http://127.0.0.1:8000`. `VITE_API_BASE_URL` can replace `/api` for separate deployment. The frontend describes historical CV metrics as historical, and displays the backend limitation warning.

### 7.2 Backend

`MMFL-Application/backend/app/main.py` creates a FastAPI app with CORS allowed for `localhost:5173` and `127.0.0.1:5173`. Startup tries `engine.ensure_available()` but does not crash the server if model initialization fails; health then reports `model_unavailable`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Reports `ok`/`model_unavailable` and load error detail |
| `GET /api/model-info` | Classes, historic metrics text, 193-feature schema, modality groups, reference node count and inference warning |
| `POST /api/predict` | Validates `PatientPayload`, runs `MMFLInference.predict`, returns prediction or 422/503 |

```mermaid
flowchart LR
    R[React app :5173] -->|/api proxy or configured API URL| F[FastAPI :8000]
    F --> S[MMFLInference]
    S --> D[Processed CSV + feature dictionary]
    S --> W[fold_01_best checkpoint]
    S --> P[Portable PyTorch Mamba/MMFL]
    P --> F
    F --> R
```

---

## 8. End-to-end model pipeline

```mermaid
flowchart LR
    A[ADNI/TADPOLE processed data] --> B[Filter AD/CN/SMCI, shuffle]
    B --> C[193 features]
    C --> D[Five modality groups]
    D --> E[Five modality linear encoders]
    E --> F[Two Mamba blocks]
    F --> G[M-GSL: five learned graphs]
    G --> H[M-GF: fused graph]
    F --> I[Normalize, flatten, decoder]
    H --> J[Chebyshev GCN]
    I --> J
    J --> K[Three logits]
    K --> L[AD / CN / SMCI]
```

The training graph is transductive: all nodes participate in forward propagation while the loss applies only to each fold's train nodes. This makes the exact graph and split protocol fundamental to interpreting the results.

---

## 9. Experimental results and verification

### 9.1 Supplied historical result

`RESULT/TADPOLE/AD_CN_SMCI/1vtAggJ6EE.json` records mean accuracy **0.9058750773 +/- 0.0169526696** and mean AUC **0.9485751940 +/- 0.0191413190**. Rounded UI text is 90.59% +/- 1.70% and 94.86% +/- 1.91%. These are reported cross-validation aggregates generated by the supplied training code, subject to the test-monitoring limitation above.

### 9.2 Integration checks completed

| Check | Status | Interpretation |
|---|---|---|
| Feature schema | Pass | 193 features, modality sizes 138/3/36/9/7, 988 reference rows |
| Portable Mamba checkpoint-layout test | Pass | fold-01 Mamba state strict-loads and produces finite CPU output shape 3x5x32 |
| Backend contract tests | Pass | Three tests passed in the prior verification run |
| Full model graph forward | Pass | Observed finite 988x3 output on Apple M4 path |
| API health/model info | Pass | Local API returned expected responses |
| Browser CSV upload to result | Pass | Exact-schema demo upload populated form and returned a result |
| Demo known-source row | Pass | Source label CN and returned class CN |

Remaining work: reproduce training from source under a controlled environment; compute class-wise sensitivity/specificity, confusion matrices and calibration; repeat inference across all checkpoints; evaluate a separate held-out cohort; quantify effect of graph extension; compare portable Mamba outputs to official implementation; and obtain clinical/ethical validation before any clinical use.

---

## 10. Research-paper preparation

### Suggested structure

1. **Abstract:** state multimodal AD/CN/SMCI classification on a 988-row processed cohort; explain five modalities, learned per-modality graphs, graph fusion and state-space modality mixing. State 10-fold historical metrics carefully and do not claim clinical deployment.
2. **Introduction/problem:** motivate research classification of neurodegenerative conditions and heterogeneous measurements.
3. **Related work positioning:** discuss multimodal, graph, and state-space approaches only with verified citations added by the authors. This repository does not provide a literature review or references.
4. **Method:** use the dimensions/equations in Sections 3 and 8, including that the Mamba sequence length is five modalities.
5. **Implementation:** report PyTorch, five modality counts, KNN 7, shared-neighbour threshold 2, 32 embeddings, Mamba 32/64/4/2, Cheby-GCN setting and optimizer schedule.
6. **Evaluation:** describe stratified ten-fold transductive protocol and explicitly say that test accuracy selects the epoch; do not label it a separate validation protocol.
7. **Results:** reproduce supplied means/stds and per-fold checkpoint metadata only after checking values; add uncertainty and class-wise metrics only if calculated.
8. **Deployment prototype:** describe the reference-graph-extension API separately from cross-validation results. Do not merge its demo success with model accuracy.
9. **Limitations/future work/conclusion:** use Section 11.

Recommended visuals: the five-modality table; training/model flow diagram; new-patient reference-graph diagram; tensor-shape table; cross-validation procedure graphic; results table with a column labelled “supplied historical result”; and a limitations table. Recommended equations are the encoder, Mamba recurrence, graph learning/fusion, normalized Laplacian, and cross-entropy. Avoid claiming novelty, causal biological meaning of graph edges, longitudinal modelling, PET usage, or numerical equivalence of portable Mamba without supporting experiments.

---

## 11. Confirmed limitations and future improvements

| Category | Confirmed issue | Practical improvement |
|---|---|---|
| Preprocessing | Only processed values are available; raw-to-feature pipeline is absent | Preserve fitted imputers/scalers/encoders and data dictionary |
| Evaluation | Test fold is evaluated every epoch and chooses best checkpoint | Split train/validation/test or use nested CV |
| Generalization | Graph is built from a fixed cohort; no external cohort evaluation | Evaluate on a truly independent cohort |
| New-row inference | New tensor portions are untrained prior/zero extensions | Train an inductive graph encoder or use a validated neighbour/message-passing insertion method |
| Fold handling | API serves fold 01 only | Validate a prescribed ensemble or select a model using an independent validation scheme |
| Clinical safety | Inputs are processed research variables and output has no calibration/clinical validation | Restrict to research, add governance, calibration and clinician-approved workflow |
| Modality sequence | Mamba modality order is fixed by dictionary order and untested | Test permutation sensitivity or use order-invariant fusion |
| Portability | PyTorch reference Mamba is not benchmarked against fused Mamba | Unit-test numerical output against official compatible version on supported hardware |
| Graph computation | Dense \(N\times N\) trainable tensors scale quadratically | Use sparse/low-rank/inductive graph parameterization |
| GCN detail | `K=1` stacks two terms but a single weight slice broadcasts across them | Make the intended polynomial order and coefficient parameterization explicit and test it |

Potential (not yet measured) concerns include class imbalance, leakage through transductive edges, dependence on data ordering, sensitivity to KNN hyperparameters, probability miscalibration, and demographic bias. They should be investigated, not presented as established findings.

---

## 12. Glossary and viva preparation

### 12.1 Glossary

| Term | Meaning in this project |
|---|---|
| AD/CN/SMCI/PMCI | Alzheimer's disease / cognitively normal / stable MCI / progressive MCI |
| Modality | One named feature group in the `.npy` feature dictionary |
| Node | One selected patient row |
| Edge | KNN-derived similarity relation between patient nodes |
| Transductive | Full graph is available during training, while loss labels are masked by fold |
| M-GSL | Multimodal graph structure learning; learns per-modality adjacency weighting |
| M-GF | Multimodal graph fusion; weights modalities and gates node pairs |
| Mamba | Selective state-space sequence module across five modality embeddings |
| GSO | Graph shift operator: scaled normalized Laplacian in `Cheb_GCN` |
| Logit | Raw class score before softmax |
| Strict loading | PyTorch requires matching state-dict keys/shapes |
| Reference-graph extension | Appends one row to reference graph and pads node-shaped tensors |

### 12.2 Thirty likely viva questions

1. **What does MMFL classify?** AD, CN and SMCI from 193 already processed multimodal variables.
2. **How many selected subjects are used?** 988 after retaining source labels 1, 2 and 3.
3. **Why is PMCI absent in the app?** The deployed task is explicitly `AD_CN_SMCI`; label 4 is filtered out.
4. **What are the five modalities?** UCSFFSX, UPENNBIOMK9, risk factor, cognitive test and ROI average groups.
5. **How many features per modality?** 138, 3, 36, 9 and 7, respectively.
6. **How are modality embeddings formed?** One independent linear projection from each modality dimension to 32.
7. **What is Mamba's sequence here?** The ordered five modality embeddings per patient, not time visits.
8. **How many Mamba blocks?** Two; the second adds a residual from its input.
9. **What is d_state?** 64 in each Mamba block.
10. **What does KNN mean here?** Per-modality nearest-patient graph construction with K=7.
11. **Why are common neighbours checked?** The code removes edges with fewer than two shared neighbours, aiming to suppress weak relations.
12. **Why add self-loops?** `feature_to_adj` adds identity after pruning to retain each node's own signal.
13. **What does M-GSL learn?** Dense, symmetric pair weights per modality, combined with learned representation cosine similarities.
14. **What does M-GF learn?** A softmax modality mixture and pairwise/threshold gates for a fused adjacency.
15. **What is the input to the graph classifier?** A decoded 32-dimensional feature per patient plus fused graph.
16. **What is the final output?** Three logits per node.
17. **Which loss is used?** Weighted cross entropy on training-mask nodes only.
18. **How many CV folds?** Ten stratified folds.
19. **What selects each checkpoint?** Best test-mask accuracy observed across 500 epochs.
20. **Why is that method limited?** The test set is repeatedly monitored and used for selection, so it is not a final untouched test.
21. **What optimizer is used?** Adam with learning rate 0.01 and weight decay 0.0009.
22. **What does dropout do?** Randomly zeros decoder/GCN activations during training; it is disabled in evaluation.
23. **Why is the graph transductive?** Forward passes contain all nodes while only loss labels are masked by fold.
24. **What do accuracy and AUC mean?** Accuracy is correct-label fraction; AUC is one-vs-rest ROC area computed by sklearn in this code.
25. **Which checkpoint serves the web app?** `fold_01_best.pth` only.
26. **Does the app use all ten checkpoints?** No, no averaging or voting is implemented.
27. **Why can a new row not simply be passed alone?** Checkpoint graph tensors are sized for 988 nodes.
28. **How does the app work around that?** It appends the row, rebuilds 989-node graphs, and extends node-specific tensors with priors.
29. **Is this clinical inference?** No; it is explicitly research-only and unvalidated out-of-sample extension.
30. **What portable change was made?** CUDA/Triton `mamba_ssm` was replaced by a PyTorch reference Mamba implementation with compatible checkpoint layout.

### 12.3 Fifteen advanced Mamba/graph questions

1. **How is stability encouraged in Mamba?** The implementation uses \(A=-\exp(A_{log})\), making continuous-time state values negative.
2. **Where is selectivity introduced?** `x_proj` derives \(\Delta,B,C\) from the current input at every modality position.
3. **Is Mamba bidirectional here?** No; it is the causal reference recurrence as coded.
4. **What is d_conv=4?** A depthwise causal convolution kernel width four before the scan.
5. **What does expand=2 do?** Doubles 32 model channels to 64 inner channels.
6. **Are modalities fused before Mamba?** They are stacked as five embeddings; Mamba mixes them sequentially.
7. **Are original KNN edges fixed?** No; M-GSL uses them as soft 0.9/0.1 initialization, not a hard mask.
8. **Are M-GSL graphs symmetric?** Trainable W is constructed symmetrically, and cosine similarity is symmetric.
9. **Is the M-GF threshold perfectly symmetric by construction?** It is mirrored from the upper triangle, although threshold choice is order-dependent.
10. **Why can dense S be costly?** It needs \(N^2\) parameters and memory.
11. **What is the GSO?** The scaled normalized Laplacian calculated from the fused graph.
12. **How high is the configured Chebyshev order?** Metadata says K=1; do not call it a multi-hop high-order filter without resolving the implementation detail.
13. **Could modality order matter?** Yes, because Mamba is sequential and no permutation-invariance test exists.
14. **Does the portable code prove original Mamba equality?** No; it proves strict parameter compatibility and finite execution only.
15. **Can graph edges be treated as causal biological connections?** No; they are feature-space KNN relationships.

### 12.4 Ten deployment/new-patient questions

1. **What must users submit?** All 193 exact processed values keyed by source column names.
2. **Can raw MRI scans be uploaded?** No.
3. **Can raw lab units be typed in?** Not safely; no raw preprocessing/unit conversion is supplied.
4. **What happens if values are missing?** Backend returns HTTP 422.
5. **Is standardization performed at request time?** No; submitted values are assumed already processed.
6. **Does the reference graph change?** It is rebuilt for the appended cohort on every request.
7. **How are new node graph parameters learned?** They are not learned; they use deterministic extensions.
8. **What is returned?** Class, three probabilities, checkpoint/method identifier and warning.
9. **Why only one fold?** An ensemble was not validated for this graph-extension design.
10. **What would make deployment stronger?** External validation, calibration, raw preprocessing assets, an inductively trained architecture, security/privacy controls and clinical governance.

---

## Implementation Verification and Evidence

| Claim | Evidence | Status |
|---|---|---|
| Data shape, label distribution and no missing/non-finite inputs | Inspected `ADNI_processed_standard_data.csv` with pandas | Verified |
| Modality names and 138/3/36/9/7 counts | `ADNI_modal_feat_dict.npy`; `utils.py:get_data` | Verified |
| Filtering, shuffle, graph construction and folds | `utils.py` | Implemented and inspected |
| Model module ordering, dimensions and formulas | `Model/models.py`, `Model/layers.py` | Implemented and inspected |
| Mamba portability mechanics | `Model/mamba_compat.py` | Implemented and inspected |
| Strict fold-01 portable Mamba state loading | `MMFL-Application/backend/tests/test_portable_mamba.py` and executed test | Verified |
| Training loop/checkpoint selection/result JSON | `main.py`, `Loss/loss_fn.py` | Implemented and inspected |
| Historical metrics | `RESULT/TADPOLE/AD_CN_SMCI/1vtAggJ6EE.json` | Artifact value verified; full retraining not reproduced |
| Ten checkpoint metadata | `fold_01_best.pth` ... `fold_10_best.pth` | Verified by inspection |
| API/frontend request flow | `backend/app/main.py`, `backend/app/service.py`, `frontend/src/main.jsx`, `vite.config.mjs` | Implemented and browser/API path previously verified |
| Reference-graph extension details | `MMFLInference._make_model` and `_extend_state` | Implemented and inspected |
| Full 988-node forward, finite output, MPS/CPU fallback, approximate 1.74 s | Prior recorded execution in this workspace | Verified for observed run only |
| Demo row CN prediction matches its original source label | `create_demo_patient_csv.py`, browser/API run and source label check | Verified integration check only |
| Official Mamba numerical equivalence, all-fold accuracy, external performance, clinical validity | No supplied comparison/experiment | Not verified |

For paper use, treat historical metrics as supplied training artifacts with the documented methodology caveat. Treat all application/demo checks as software integration evidence, never as evidence of general clinical accuracy.
