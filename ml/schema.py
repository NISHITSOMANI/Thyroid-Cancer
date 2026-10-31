"""
Dataset schema and configuration for ThyroScreen.
Corresponds to the 21 input attributes and 3 target classes of the KEEL / UCI ANN Thyroid dataset.
"""

from typing import List, Dict, Any

# Ordered list of feature names exactly matching thyroid.dat and ann-train.data
FEATURE_NAMES: List[str] = [
    "Age",
    "Sex",
    "On_thyroxine",
    "Query_on_thyroxine",
    "On_antithyroid_medication",
    "Sick",
    "Pregnant",
    "Thyroid_surgery",
    "I131_treatment",
    "Query_hypothyroid",
    "Query_hyperthyroid",
    "Lithium",
    "Goitre",
    "Tumor",
    "Hypopituitary",
    "Psych",
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI",
]

# Continuous vs Binary features
CONTINUOUS_FEATURES: List[str] = [
    "Age",
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI",
]

BINARY_FEATURES: List[str] = [
    "Sex",
    "On_thyroxine",
    "Query_on_thyroxine",
    "On_antithyroid_medication",
    "Sick",
    "Pregnant",
    "Thyroid_surgery",
    "I131_treatment",
    "Query_hypothyroid",
    "Query_hyperthyroid",
    "Lithium",
    "Goitre",
    "Tumor",
    "Hypopituitary",
    "Psych",
]

# Clinical Target Mapping
# In KEEL / UCI ANN (Quinlan's Garvan Institute hypothyroid study):
# 1: Primary (Overt) Hypothyroid (Very high TSH, Low TT4 / FTI)
# 2: Compensated (Subclinical) Hypothyroid (Elevated TSH, Normal TT4 / FTI)
# 3: Normal (Euthyroid / Negative)
CLASS_MAPPING: Dict[int, str] = {
    1: "Hypothyroid",
    2: "Hypothyroid (Subclinical)",
    3: "Normal",
}

CLASS_DESCRIPTIONS: Dict[int, str] = {
    1: "Hypothyroid (Primary / Overt): Significantly elevated TSH accompanied by low thyroid hormone output (low TT4/FTI).",
    2: "Hypothyroid (Subclinical): Mildly elevated TSH with maintained thyroid hormone output (normal TT4/FTI).",
    3: "Normal (Euthyroid): Thyroid hormone regulation appears balanced within reference bounds.",
}

# Plausibility and Out-of-Distribution (OOD) boundaries (in normalized dataset scale & raw clinic scale)
# KEEL values are normalized between [0, 1] approximations.
FEATURE_BOUNDS: Dict[str, Dict[str, float]] = {
    "Age": {"min": 0.0, "max": 1.0, "raw_min": 1.0, "raw_max": 100.0},
    "TSH": {"min": 0.0, "max": 0.60, "raw_min": 0.0, "raw_max": 50.0},
    "T3": {"min": 0.0, "max": 0.25, "raw_min": 0.0, "raw_max": 10.0},
    "TT4": {"min": 0.0, "max": 0.70, "raw_min": 0.0, "raw_max": 300.0},
    "T4U": {"min": 0.0, "max": 0.30, "raw_min": 0.1, "raw_max": 2.5},
    "FTI": {"min": 0.0, "max": 0.70, "raw_min": 1.0, "raw_max": 350.0},
}
