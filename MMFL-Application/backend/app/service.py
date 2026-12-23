from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from utils import feature_to_adj  # noqa: E402

CLASS_NAMES = ["AD", "CN", "SMCI"]


class MMFLInference:
    """Loads one published fold and attaches a submitted row to its reference graph.

    The research code trains node-specific M-GSL/M-GF parameters.  A genuinely
    inductive checkpoint was not supplied, so a new node is appended to the
    original 988-node reference cohort and receives untrained, deterministic
    graph-extension values.  This preserves the trained architecture and is
    intentionally reported as research-only out-of-sample inference.
    """
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.csv = ROOT / "DATASET/TADPOLE/ADNI_processed_standard_data.csv"
        self.dictionary_path = ROOT / "DATASET/TADPOLE/ADNI_modal_feat_dict.npy"
        self.checkpoint_path = ROOT / "RESULT/TADPOLE/AD_CN_SMCI/Model_Weights/fold_01_best.pth"
        self.modalities: dict[str, list[str]] = np.load(self.dictionary_path, allow_pickle=True).item()
        source = pd.read_csv(self.csv, low_memory=False)
        self.features = list(source.columns[:-1])
        # Exact rows and ordering used by get_data for this task (seed zero shuffle).
        source = source[source.iloc[:, -1].isin([1, 2, 3])].copy()
        self.reference = source.sample(frac=1, random_state=0).reset_index(drop=True)
        self.reference_x = self.reference[self.features].astype(float)
        self.feature_indexes = [[self.features.index(f) for f in values] for values in self.modalities.values()]
        self.loaded = False
        self.load_error: str | None = None
        self._model: Any | None = None

    def schema(self) -> dict[str, Any]:
        return {"features": self.features, "modalities": self.modalities,
                "reference_nodes": len(self.reference), "classes": CLASS_NAMES}

    def _extend_state(self, state: dict[str, torch.Tensor], adjacency: torch.Tensor) -> dict[str, torch.Tensor]:
        """Pad node-indexed learned tensors for exactly one submitted patient."""
        n = adjacency.shape[1]
        result: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("M_GSL.Ws_Parameter") and value.ndim == 2:
                # Retain all learned reference edges; initialize only the new node
                # from the same 0.9/0.1 graph prior used by the original model.
                extended = adjacency[int(key.rsplit('.', 1)[-1])] * .9 + (1 - adjacency[int(key.rsplit('.', 1)[-1])]) * .1
                extended[: value.shape[0], : value.shape[1]] = value
                result[key] = extended
            elif key == "M_GF.S" and value.ndim == 2:
                extended = torch.zeros((n, n), dtype=value.dtype)
                extended[: value.shape[0], : value.shape[1]] = value
                result[key] = extended
            elif key == "M_GF.Theta" and value.ndim == 2:
                # Theta is stored as one threshold per node (N, 1); its square
                # symmetric matrix is formed later by M_GF.Thred_proj.
                extended = torch.full((n, 1), -5, dtype=value.dtype)
                extended[: value.shape[0], :] = value
                result[key] = extended
            else:
                result[key] = value
        return result

    def _make_model(self, values: np.ndarray) -> tuple[Any, torch.Tensor]:
        combined = np.vstack([self.reference_x.to_numpy(dtype=np.float32), values.astype(np.float32)])
        adjacency = torch.stack([torch.from_numpy(feature_to_adj(combined[:, [self.features.index(f) for f in fields]], 7, 2)).float()
                                 for fields in self.modalities.values()]).to(self.device)
        # Keep the model import lazy so schema/health diagnostics remain fast.
        from Model.models import MMFL
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        model = MMFL(adjacency, 3, self.feature_indexes, self.device, GCN_Model="Cheby_GCN", hidden=32, K=1, P=.6, Dim_emb=32).to(self.device)
        model.load_state_dict(self._extend_state(checkpoint["model_state_dict"], adjacency), strict=True)
        model.eval()
        return model, torch.from_numpy(combined).float().to(self.device)

    def ensure_available(self) -> None:
        if self.loaded:
            return
        if self.load_error:
            raise RuntimeError(self.load_error)
        try:
            # Validate the portable Mamba implementation/checkpoint without a graph pass.
            self._model, _ = self._make_model(self.reference_x.iloc[[0]].to_numpy())
            self.loaded = True
        except Exception as exc:
            self.load_error = f"MMFL model could not load: {exc}"
            raise RuntimeError(self.load_error) from exc

    def predict(self, features: dict[str, float | None]) -> dict[str, Any]:
        missing = [f for f in self.features if f not in features or features[f] is None]
        if missing:
            raise ValueError(f"Missing {len(missing)} required processed features: {', '.join(missing[:8])}")
        values = np.array([[float(features[f]) for f in self.features]], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("All submitted feature values must be finite numbers.")
        self.ensure_available()
        # Model topology depends on the appended patient's graph; do not reuse an
        # adjacency/model whose node-shaped graph parameters belong to another row.
        model, x = self._make_model(values)
        with torch.no_grad():
            logits, _ = model(x)
            probability = torch.softmax(logits[-1], dim=0).detach().cpu().numpy()
        return {"predicted_class": CLASS_NAMES[int(probability.argmax())],
                "probabilities": {name: round(float(score), 6) for name, score in zip(CLASS_NAMES, probability)},
                "model": "MMFL", "classification_task": "AD_CN_SMCI",
                "checkpoint": self.checkpoint_path.name,
                "inference_method": "single-fold reference-graph extension",
                "warning": "Research-use-only out-of-sample graph extension; not equivalent to reported transductive cross-validation."}
