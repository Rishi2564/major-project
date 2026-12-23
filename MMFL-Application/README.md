# MMFL — Alzheimer's Disease Classification

This application serves the supplied **AD_CN_SMCI** MMFL checkpoints only. It is a research interface, not a medical device or clinical diagnosis.

## Start locally

From the repository root, use two terminals:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r MMFL-Application/backend/requirements.txt
cd MMFL-Application/backend
uvicorn app.main:app --reload --port 8000
```

```bash
cd MMFL-Application/frontend
npm install
npm run dev
```

Open the Vite URL, normally `http://localhost:5173`. API documentation is at `http://localhost:8000/docs`.

During local development the Vite server proxies `/api` to the backend, so no
browser CORS configuration is needed. For a separately deployed API, set
`VITE_API_BASE_URL` to its API base URL before building the frontend.

## Input contract and preprocessing

The API accepts `{"features": {"exact processed column": numeric value}}`. The form obtains its exact 193-feature schema from `/api/model-info`; a CSV upload must have those same headers and one row. The repository contains only post-processed/standardized values—not a fitted preprocessing pipeline or raw-data preprocessing scripts—so the application deliberately accepts these exact processed variables instead of inventing transformations, imputations, units, or raw-field encoders.

The five true modalities are UCSFFSX structural MRI features (138), UPENNBIOMK9 CSF biomarkers (3), risk/demographic/genetic variables (36), cognitive tests (9), and ROI averages (7). There is no PET feature group in this saved model.

## Graph inference method and limitation

Training uses 988 selected AD/CN/SMCI nodes, a per-modality KNN graph (K=7, remove edges with fewer than two common neighbours), and **node-sized learned M-GSL/M-GF tensors**. Those checkpoint tensors mean ordinary single-row inference is not defined.

For a new row, the backend appends it to the identically selected and seed-shuffled 988-row reference cohort, reconstructs each modality graph with the original function, loads the original MMFL architecture and `fold_01_best.pth`, and pads only the new row/column of node-specific graph tensors with the original graph priors. It then returns the appended node's softmax. This is architecture-preserving reference-graph extension, but it is not equivalent to original transductive held-out-fold evaluation. A single checkpoint is deliberately used: the supplied folds were trained on overlapping transductive graphs, and combining them would not establish a validated ensemble.

Historical results displayed in the UI are the supplied report: accuracy **90.59% ± 1.70%** and AUC **94.86% ± 1.91%**. They are never presented as individual confidence.

## API

- `GET /api/health`
- `GET /api/model-info`
- `POST /api/predict`

The application includes a PyTorch-only Mamba-1 reference implementation that
uses the original checkpoint parameter layout and selective-scan recurrence.
It does not require `mamba-ssm`, CUDA, or a GPU. It is slower than the fused
CUDA kernel, but is appropriate for occasional CPU/Mac predictions.

For a local end-to-end demonstration only, create an exact-schema one-row CSV
from the included research dataset with:

```bash
python MMFL-Application/backend/scripts/create_demo_patient_csv.py
```

This creates `MMFL-Application/demo_patient_from_research_dataset.csv` without
the label column. It is not a new patient record and must not be used as a
clinical example.
