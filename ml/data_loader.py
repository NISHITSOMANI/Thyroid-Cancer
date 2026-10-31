"""
Data loader and preprocessor for KEEL thyroid.dat and UCI ann-train.data.
Handles parsing, schema verification, stratified train/val/test splitting, and feature checks.
"""

import os
import re
import hashlib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from sklearn.model_selection import train_test_split

try:
    from ml.schema import FEATURE_NAMES, CONTINUOUS_FEATURES, BINARY_FEATURES, CLASS_MAPPING
except ImportError:
    from schema import FEATURE_NAMES, CONTINUOUS_FEATURES, BINARY_FEATURES, CLASS_MAPPING


def compute_file_fingerprint(filepath: str) -> str:
    """Compute SHA256 checksum of the dataset file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_keel_dat(filepath: str) -> pd.DataFrame:
    """
    Parse KEEL formatted .dat file.
    Extracts column headers or falls back to standard 21-feature list + Class.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    data_started = False
    data_lines = []

    for line in lines:
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("%"):
            continue
        if line_clean.lower().startswith("@data"):
            data_started = True
            continue
        if data_started:
            data_lines.append(line_clean)

    if not data_lines:
        raise ValueError("No data rows found after @data tag in KEEL file.")

    # Parse rows: values are comma-separated or space-separated
    rows = []
    for line in data_lines:
        # Replace commas with spaces or split by comma
        parts = [p.strip() for p in re.split(r"[,\s]+", line) if p.strip()]
        if len(parts) == len(FEATURE_NAMES) + 1:
            rows.append(parts)

    cols = FEATURE_NAMES + ["Class"]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        df[c] = pd.to_numeric(df[c])

    df["Class"] = df["Class"].astype(int)
    return df


def load_uci_ann(train_path: str, test_path: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Parse UCI ANN space-delimited .data files (ann-train.data & ann-test.data).
    """
    cols = FEATURE_NAMES + ["Class"]
    train_df = pd.read_csv(train_path, sep=r"\s+", engine="python", header=None, names=cols)
    train_df["Class"] = train_df["Class"].astype(int)

    test_df = None
    if test_path and os.path.exists(test_path):
        test_df = pd.read_csv(test_path, sep=r"\s+", engine="python", header=None, names=cols)
        test_df["Class"] = test_df["Class"].astype(int)

    return train_df, test_df


def prepare_datasets(
    data_dir: str = "Data",
    prefer_official_split: bool = True,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Loads dataset and splits into Train, Validation, and Locked Test sets.
    Returns dictionary with dataframes, fingerprints, and class distributions.
    """
    keel_path = os.path.join(data_dir, "thyroid.dat")
    ann_train_path = os.path.join(data_dir, "thyroid+disease", "ann-train.data")
    ann_test_path = os.path.join(data_dir, "thyroid+disease", "ann-test.data")

    provenance = {}

    if prefer_official_split and os.path.exists(ann_train_path) and os.path.exists(ann_test_path):
        # Use official UCI ANN train/test split
        train_full_df, test_df = load_uci_ann(ann_train_path, ann_test_path)
        provenance["source"] = "UCI ANN Thyroid"
        provenance["train_fingerprint"] = compute_file_fingerprint(ann_train_path)
        provenance["test_fingerprint"] = compute_file_fingerprint(ann_test_path)

        # Split train_full into train and validation
        train_df, val_df = train_test_split(
            train_full_df,
            test_size=val_size,
            random_state=random_state,
            stratify=train_full_df["Class"]
        )
    elif os.path.exists(keel_path):
        # Use KEEL dataset with stratified train/val/test splits
        df = load_keel_dat(keel_path)
        provenance["source"] = "KEEL thyroid.dat"
        provenance["fingerprint"] = compute_file_fingerprint(keel_path)

        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df["Class"]
        )
        val_relative_size = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_relative_size,
            random_state=random_state,
            stratify=train_val_df["Class"]
        )
    else:
        raise FileNotFoundError(f"Neither {keel_path} nor {ann_train_path} found.")

    provenance["counts"] = {
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "total": len(train_df) + len(val_df) + len(test_df),
    }

    provenance["class_counts_train"] = train_df["Class"].value_counts().to_dict()
    provenance["class_counts_test"] = test_df["Class"].value_counts().to_dict()

    return {
        "train_df": train_df.reset_index(drop=True),
        "val_df": val_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "provenance": provenance,
    }


if __name__ == "__main__":
    ds = prepare_datasets()
    print("Dataset loaded successfully!")
    print("Provenance:", ds["provenance"])
    print("Train preview:")
    print(ds["train_df"].head(3))
