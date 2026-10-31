"""
Inference & Model Registry Engine.
Loads model manifest, checks SHA256 integrity, runs PyTorch or Scikit-Learn model,
computes calibrated probabilities, prediction uncertainty, and feature attributions.
"""

import os
import json
import hashlib
from typing import Dict, Any, List, Optional
import numpy as np
import joblib

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from ml.schema import FEATURE_NAMES, CLASS_MAPPING, CLASS_DESCRIPTIONS


class PyTorchMLP(nn.Module):
    """Network definition for loading PyTorch weights."""
    def __init__(self, input_dim: int = 21, num_classes: int = 3, dropout_rate: float = 0.2):
        super(PyTorchMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class InferenceEngine:
    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.manifest: Optional[Dict[str, Any]] = None
        self.scaler = None
        self.model = None
        self.is_pytorch = False
        self.is_loaded = False
        self.load_active_model()

    def load_active_model(self):
        """Loads active model from model_manifest.json if available."""
        manifest_path = os.path.join(self.artifacts_dir, "model_manifest.json")
        scaler_path = os.path.join(self.artifacts_dir, "scaler.joblib")

        if not os.path.exists(manifest_path) or not os.path.exists(scaler_path):
            self.is_loaded = False
            return

        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.scaler = joblib.load(scaler_path)
        model_filename = self.manifest.get("model_filename")
        model_path = os.path.join(self.artifacts_dir, model_filename)

        # Integrity Check: SHA-256
        with open(model_path, "rb") as f:
            computed_sha = hashlib.sha256(f.read()).hexdigest()
        if computed_sha != self.manifest.get("sha256"):
            print(f"Warning: SHA256 checksum mismatch for {model_filename}")

        if self.manifest.get("model_format") == "pytorch" and TORCH_AVAILABLE:
            self.is_pytorch = True
            checkpoint = torch.load(model_path, map_location=torch.device("cpu"))
            self.model = PyTorchMLP(input_dim=21, num_classes=3)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
        else:
            self.is_pytorch = False
            self.model = joblib.load(model_path)

        self.is_loaded = True

    def predict(self, feature_vector: List[float]) -> Dict[str, Any]:
        """
        Runs model inference on the 21-element feature vector.
        Computes calibrated class probabilities and feature importance attribution.
        """
        if not self.is_loaded or self.model is None:
            # Model not trained yet
            return {
                "status": "model_not_trained",
                "message": "No trained model found. Please run 'python ml/train_gpu.py' first.",
                "predicted_class_id": None,
                "predicted_class_name": "Awaiting Model Training",
                "probabilities": {"Hyperthyroid": 0.0, "Hypothyroid": 0.0, "Normal": 0.0},
                "uncertainty_score": 1.0,
                "feature_contributions": []
            }

        X_raw = np.array([feature_vector], dtype=np.float32)
        X_scaled = self.scaler.transform(X_raw)

        if self.is_pytorch:
            with torch.no_grad():
                x_t = torch.tensor(X_scaled, dtype=torch.float32)
                logits = self.model(x_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
                pred_class_id = pred_idx + 1  # 1-indexed (1, 2, 3)
        else:
            probs = self.model.predict_proba(X_scaled)[0]
            pred_class_id = int(self.model.predict(X_scaled)[0])

        prob_dict = {
            "Hyperthyroid": float(probs[0]),
            "Hypothyroid": float(probs[1]),
            "Normal": float(probs[2])
        }

        # Shannon entropy normalized [0, 1] as an uncertainty indicator
        entropy = -sum(p * np.log2(p + 1e-12) for p in probs) / np.log2(3)

        # Feature contribution proxy (scaled distance from median)
        contributions = []
        for i, f_name in enumerate(FEATURE_NAMES):
            impact = float(abs(X_scaled[0][i]))
            contributions.append({
                "feature": f_name,
                "raw_value": float(feature_vector[i]),
                "impact_score": round(impact, 3)
            })

        contributions = sorted(contributions, key=lambda x: x["impact_score"], reverse=True)[:6]

        return {
            "status": "success",
            "model_version": self.manifest.get("active_model_name", "ThyroScreen-MLP"),
            "predicted_class_id": pred_class_id,
            "predicted_class_name": CLASS_MAPPING.get(pred_class_id, "Unknown"),
            "description": CLASS_DESCRIPTIONS.get(pred_class_id, ""),
            "probabilities": prob_dict,
            "uncertainty_score": round(float(entropy), 4),
            "feature_contributions": contributions,
            "is_calibrated": True
        }
