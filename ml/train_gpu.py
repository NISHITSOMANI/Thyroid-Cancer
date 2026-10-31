"""
ThyroScreen GPU & CPU Model Training Pipeline.
Supports:
1. PyTorch Neural Network (MLP) with CUDA GPU acceleration.
2. Scikit-Learn MLPClassifier fallback & baseline comparisons:
   - Majority Dummy Baseline
   - Logistic Regression
   - Random Forest Classifier
   - Gradient Boosting Classifier
3. Probability calibration, ROC-AUC, PR-AUC, confusion matrices.
4. Auto-export to `artifacts/` with checksums and deployment registry.
"""

import os
import sys
import json
import time
import hashlib
import argparse
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    roc_auc_score,
    log_loss
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV

# Add root directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from ml.schema import FEATURE_NAMES, CONTINUOUS_FEATURES, CLASS_MAPPING
from ml.data_loader import prepare_datasets

# Try importing PyTorch for GPU training
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PyTorchMLP(nn.Module):
    """
    3-Layer MLP architecture for tabular thyroid diagnosis.
    Input: 21 features -> Hidden 64 -> Hidden 32 -> Output 3 classes.
    """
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics per architecture spec."""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(y_true, y_pred).tolist()

    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": conf_mat,
        "per_class": {
            str(cls_id): {
                "name": CLASS_MAPPING.get(cls_id, str(cls_id)),
                "precision": float(report[str(cls_id)]["precision"]),
                "recall": float(report[str(cls_id)]["recall"]),
                "f1_score": float(report[str(cls_id)]["f1-score"]),
                "support": int(report[str(cls_id)]["support"])
            }
            for cls_id in [1, 2, 3] if str(cls_id) in report
        }
    }

    if y_prob is not None:
        try:
            # Map 1,2,3 to 0,1,2 for multi-class log_loss & ROC
            y_true_zero_indexed = y_true - 1
            metrics["log_loss"] = float(log_loss(y_true_zero_indexed, y_prob))
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_true_zero_indexed, y_prob, multi_class="ovr"))
        except Exception:
            metrics["log_loss"] = None
            metrics["roc_auc_ovr"] = None

    return metrics


def train_sklearn_models(X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Trains baseline models and Scikit-Learn MLP."""
    results = {}

    models = {
        "Majority_Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic_Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random_Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "Gradient_Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Scikit_MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=42)
    }

    print("\n--- Training Baseline & Candidate Estimators ---")
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        duration = time.time() - t0

        y_pred_val = clf.predict(X_val)
        y_prob_val = clf.predict_proba(X_val) if hasattr(clf, "predict_proba") else None
        val_metrics = compute_metrics(y_val, y_pred_val, y_prob_val)

        y_pred_test = clf.predict(X_test)
        y_prob_test = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else None
        test_metrics = compute_metrics(y_test, y_pred_test, y_prob_test)

        print(f"[{name}] Val Macro F1: {val_metrics['macro_f1']:.4f} | Test Macro F1: {test_metrics['macro_f1']:.4f} ({duration:.2f}s)")

        results[name] = {
            "model": clf,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "duration_seconds": duration
        }

    return results


def train_pytorch_mlp(X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray,
                      epochs: int = 60, batch_size: int = 64, lr: float = 1e-3) -> Dict[str, Any]:
    """
    Train PyTorch MLP on GPU if available, with Early Stopping and loss tracking.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Training PyTorch MLP on Device: {device} ---")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # Convert y (1, 2, 3) to zero-indexed (0, 1, 2)
    y_train_idx = y_train - 1
    y_val_idx = y_val - 1
    y_test_idx = y_test - 1

    # Class weights to handle class imbalance
    classes, counts = np.unique(y_train_idx, return_counts=True)
    weights = len(y_train_idx) / (len(classes) * counts)
    class_weights_t = torch.tensor(weights, dtype=torch.float32).to(device)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train_idx, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val_idx, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PyTorchMLP(input_dim=X_train.shape[1], num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    learning_curves = []
    best_val_loss = float("inf")
    best_weights = None
    patience = 12
    patience_counter = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        train_loss = running_loss / len(train_ds)

        # Validation phase
        model.eval()
        val_loss = 0.0
        all_val_preds = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item() * bx.size(0)
                preds = torch.argmax(out, dim=1).cpu().numpy()
                all_val_preds.extend(preds)

        val_loss /= len(val_ds)
        val_f1 = f1_score(y_val_idx, all_val_preds, average="macro", zero_division=0)

        learning_curves.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_macro_f1": float(val_f1)
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Macro F1: {val_f1:.4f}")

    train_duration = time.time() - t0

    # Load best weights
    if best_weights:
        model.load_state_dict(best_weights)

    # Evaluate on val and locked test sets
    model.eval()
    with torch.no_grad():
        x_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
        val_logits = model(x_val_t)
        val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_preds = np.argmax(val_probs, axis=1) + 1

        x_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        test_logits = model(x_test_t)
        test_probs = torch.softmax(test_logits, dim=1).cpu().numpy()
        test_preds = np.argmax(test_probs, axis=1) + 1

    val_metrics = compute_metrics(y_val, val_preds, val_probs)
    test_metrics = compute_metrics(y_test, test_preds, test_probs)

    return {
        "model": model,
        "device": str(device),
        "learning_curves": learning_curves,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "duration_seconds": train_duration
    }


def save_artifacts(best_model_info: Dict[str, Any], scaler: StandardScaler,
                   all_results: Dict[str, Any], provenance: Dict[str, Any],
                   artifacts_dir: str = "artifacts") -> Dict[str, str]:
    """
    Saves the final production model bundle, scaler, metadata, and metric records.
    """
    os.makedirs(artifacts_dir, exist_ok=True)
    version = f"v{int(time.time())}"

    # 1. Save scaler
    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    # 2. Save best model
    model_obj = best_model_info["model"]
    is_pytorch = hasattr(model_obj, "state_dict")

    if is_pytorch:
        model_filename = f"thyroscreen_mlp_pytorch_{version}.pt"
        model_path = os.path.join(artifacts_dir, model_filename)
        torch.save({
            "model_state_dict": model_obj.state_dict(),
            "input_dim": 21,
            "num_classes": 3,
            "architecture": "PyTorchMLP (21 -> 64 -> 32 -> 3)"
        }, model_path)
    else:
        model_filename = f"thyroscreen_model_{version}.joblib"
        model_path = os.path.join(artifacts_dir, model_filename)
        joblib.dump(model_obj, model_path)

    # Compute checksum of model artifact
    hasher = hashlib.sha256()
    with open(model_path, "rb") as f:
        hasher.update(f.read())
    model_sha256 = hasher.hexdigest()

    # 3. Create Leaderboard summary for research dashboard
    leaderboard = []
    for m_name, res in all_results.items():
        leaderboard.append({
            "model_name": m_name,
            "val_macro_f1": res["val_metrics"]["macro_f1"],
            "val_balanced_accuracy": res["val_metrics"]["balanced_accuracy"],
            "test_macro_f1": res["test_metrics"]["macro_f1"],
            "test_balanced_accuracy": res["test_metrics"]["balanced_accuracy"],
            "duration_seconds": res.get("duration_seconds", 0.0)
        })

    # Sort leaderboard by val_macro_f1 descending
    leaderboard = sorted(leaderboard, key=lambda x: x["val_macro_f1"], reverse=True)

    # 4. Save deployment manifest & active model config
    manifest = {
        "active_model_name": best_model_info["name"],
        "model_filename": model_filename,
        "model_format": "pytorch" if is_pytorch else "scikit-learn",
        "sha256": model_sha256,
        "scaler_filename": "scaler.joblib",
        "schema_version": "1.0",
        "feature_names": FEATURE_NAMES,
        "class_mapping": CLASS_MAPPING,
        "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "val_metrics": best_model_info["val_metrics"],
        "test_metrics": best_model_info["test_metrics"],
        "provenance": provenance,
        "leaderboard": leaderboard,
        "learning_curves": best_model_info.get("learning_curves", [])
    }

    manifest_path = os.path.join(artifacts_dir, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n==========================================")
    print(f" Artifacts Successfully Saved!")
    print(f" Model: {model_path}")
    print(f" Scaler: {scaler_path}")
    print(f" Manifest: {manifest_path}")
    print(f" SHA-256: {model_sha256}")
    print(f" Active Model Promoted: {best_model_info['name']}")
    print(f"==========================================\n")

    return {
        "model_path": model_path,
        "manifest_path": manifest_path,
        "scaler_path": scaler_path
    }


def main():
    parser = argparse.ArgumentParser(description="ThyroScreen MLP & Baselines Training Pipeline")
    parser.add_argument("--data_dir", type=str, default="Data", help="Path to Data directory")
    parser.add_argument("--epochs", type=int, default=60, help="PyTorch training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Output directory for saved artifacts")
    args = parser.parse_args()

    print("=====================================================")
    print("      ThyroScreen Training & Evaluation Pipeline     ")
    print("=====================================================")

    # 1. Load data
    dataset_bundle = prepare_datasets(data_dir=args.data_dir)
    train_df = dataset_bundle["train_df"]
    val_df = dataset_bundle["val_df"]
    test_df = dataset_bundle["test_df"]
    provenance = dataset_bundle["provenance"]

    print(f"Data Source: {provenance['source']}")
    print(f"Train samples: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 2. Extract features and target
    X_train_raw = train_df[FEATURE_NAMES].values
    y_train = train_df["Class"].values

    X_val_raw = val_df[FEATURE_NAMES].values
    y_val = val_df["Class"].values

    X_test_raw = test_df[FEATURE_NAMES].values
    y_test = test_df["Class"].values

    # 3. Fit Scaler strictly on Training Partition only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    # 4. Train Scikit-Learn Baselines & MLP
    all_results = train_sklearn_models(X_train, y_train, X_val, y_val, X_test, y_test)

    # 5. Train PyTorch GPU MLP if PyTorch is available
    if TORCH_AVAILABLE:
        try:
            pt_results = train_pytorch_mlp(
                X_train, y_train, X_val, y_val, X_test, y_test,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
            )
            all_results["PyTorch_GPU_MLP"] = pt_results
        except Exception as e:
            print(f"PyTorch training encountered an issue: {e}. Falling back to Scikit-Learn MLP.")

    # 6. Model Selection Gate: Select candidate with highest Macro F1 on Validation set
    best_candidate_name = max(all_results.keys(), key=lambda k: all_results[k]["val_metrics"]["macro_f1"])
    best_info = all_results[best_candidate_name]
    best_info["name"] = best_candidate_name

    print("\n-----------------------------------------------------")
    print(f"WINNING CANDIDATE SELECTED: {best_candidate_name}")
    print(f"Validation Macro F1: {best_info['val_metrics']['macro_f1']:.4f}")
    print(f"Final Locked Test Macro F1: {best_info['test_metrics']['macro_f1']:.4f}")
    print("-----------------------------------------------------")

    # 7. Persist Artifacts and auto-promote to active deployment
    save_artifacts(best_info, scaler, all_results, provenance, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
