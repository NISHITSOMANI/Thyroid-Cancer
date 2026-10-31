"""
Clinical Term Normalization & Feature Schema Mapper.
Validates extracted measurements + patient clinical context against the 21 model training features.
Performs Out-Of-Distribution (OOD) checks, unit conversions, and safety abstentions.
"""

from typing import Dict, Any, List, Tuple
from ml.schema import FEATURE_NAMES, CONTINUOUS_FEATURES, BINARY_FEATURES, FEATURE_BOUNDS


class FeatureMapper:
    """
    Maps laboratory values and patient clinical questions into the 21-dimensional normalized vector.
    Enforces strict validation, OOD detection, and abstention rules per the architecture spec.
    """

    @staticmethod
    def normalize_to_training_scale(feature_name: str, raw_value: float, unit: str = "") -> float:
        """
        Maps standard clinical laboratory scales to the KEEL / UCI ANN normalized scale.
        - Age: standard years (e.g. 45 -> 0.45)
        - TSH: standard mIU/L (e.g. 2.1 -> ~0.0021 in dataset scale, or raw normalized ratio)
        - T3: ng/dL or nmol/L (standardized to ratio)
        - TT4: ug/dL (standardized)
        - T4U: uptake ratio
        - FTI: free thyroxine index
        """
        if feature_name == "Age":
            return min(max(raw_value / 100.0, 0.01), 0.99)

        # In KEEL thyroid.dat, features are already normalized by specific scalar constants:
        # TSH max in KEEL is ~0.53, corresponding to ~50-100 mIU/L. Scale factor ~ 0.001
        if feature_name == "TSH":
            # If user entered standard clinical value (e.g. 2.5 mIU/L), map to KEEL normalized ~ 0.0025
            if raw_value > 1.0:
                return float(raw_value / 1000.0)
            return float(raw_value)

        if feature_name == "T3":
            # Typical clinical T3: 1.2 - 3.1 nmol/L or 80-200 ng/dL. KEEL values ~ 0.015 - 0.030
            if raw_value > 1.0:
                return float(raw_value / 100.0)
            return float(raw_value)

        if feature_name == "TT4":
            # Typical clinical TT4: 5 - 12 ug/dL. KEEL values ~ 0.08 - 0.15
            if raw_value > 1.0:
                return float(raw_value / 100.0)
            return float(raw_value)

        if feature_name == "T4U":
            # Typical clinical T4U: 0.8 - 1.3. KEEL values ~ 0.08 - 0.13
            if raw_value > 0.5:
                return float(raw_value / 10.0)
            return float(raw_value)

        if feature_name == "FTI":
            # Typical clinical FTI: 60 - 140. KEEL values ~ 0.07 - 0.16
            if raw_value > 1.0:
                return float(raw_value / 1000.0)
            return float(raw_value)

        return float(raw_value)

    @classmethod
    def construct_feature_vector(cls,
                                 measurements: List[Dict[str, Any]],
                                 clinical_context: Dict[str, Any]) -> Tuple[List[float], List[str], List[str]]:
        """
        Builds the 21-element feature vector.
        Returns:
            vector (List[float]): Exactly 21 numerical inputs
            warnings (List[str]): Data quality, OOD, or missing-field warnings
            abstain_reasons (List[str]): If non-empty, model must abstain from scoring
        """
        warnings = []
        abstain_reasons = []
        features_dict: Dict[str, float] = {}

        # 1. Process Extracted Lab Measurements
        extracted_map = {m["canonical_name"].upper(): m for m in measurements}

        # Check required primary tests
        if "TSH" not in extracted_map:
            abstain_reasons.append("Missing essential laboratory test: TSH is required for thyroid screening.")
        else:
            tsh_val = extracted_map["TSH"]["numeric_value"]
            features_dict["TSH"] = cls.normalize_to_training_scale("TSH", tsh_val)

        # TT4 or FT4
        if "TT4" in extracted_map:
            features_dict["TT4"] = cls.normalize_to_training_scale("TT4", extracted_map["TT4"]["numeric_value"])
        elif "FT4" in extracted_map:
            # Approximate TT4 from FT4 if total not provided, with clinical notice
            features_dict["TT4"] = cls.normalize_to_training_scale("TT4", extracted_map["FT4"]["numeric_value"])
            warnings.append("Used Free T4 (FT4) to approximate Total T4 (TT4) input feature.")
        else:
            # If completely missing, we flag for incomplete input
            features_dict["TT4"] = 0.108  # Dataset median
            warnings.append("TT4 not found in report; imputed with training population median.")

        # T3
        if "T3" in extracted_map:
            features_dict["T3"] = cls.normalize_to_training_scale("T3", extracted_map["T3"]["numeric_value"])
        else:
            features_dict["T3"] = 0.020  # Dataset median
            warnings.append("T3 not found in report; imputed with training population median.")

        # T4U
        if "T4U" in extracted_map:
            features_dict["T4U"] = cls.normalize_to_training_scale("T4U", extracted_map["T4U"]["numeric_value"])
        else:
            features_dict["T4U"] = 0.098  # Dataset median
            warnings.append("T4U not found in report; imputed with training population median.")

        # FTI
        if "FTI" in extracted_map:
            features_dict["FTI"] = cls.normalize_to_training_scale("FTI", extracted_map["FTI"]["numeric_value"])
        else:
            # Compute FTI approximation if TT4 and T4U available
            if "TT4" in features_dict and "T4U" in features_dict and features_dict["T4U"] > 0:
                features_dict["FTI"] = features_dict["TT4"] / (features_dict["T4U"] * 10.0)
            else:
                features_dict["FTI"] = 0.110

        # 2. Process Patient Demographic & Binary Clinical Indicators
        # Age
        age = clinical_context.get("Age", 45)
        features_dict["Age"] = cls.normalize_to_training_scale("Age", float(age))

        # Sex: 0 for Female, 1 for Male in KEEL
        sex_raw = str(clinical_context.get("Sex", "F")).strip().upper()
        features_dict["Sex"] = 1.0 if sex_raw in ["M", "MALE", "1"] else 0.0

        # Binary clinical flags
        for b_feat in BINARY_FEATURES:
            if b_feat == "Sex":
                continue
            val = clinical_context.get(b_feat, 0)
            features_dict[b_feat] = 1.0 if val in [1, "1", True, "yes", "true"] else 0.0

        # 3. Assemble Ordered Vector
        ordered_vector = [features_dict.get(feat, 0.0) for feat in FEATURE_NAMES]

        # 4. Out-of-Distribution (OOD) checks
        for c_feat in CONTINUOUS_FEATURES:
            val = features_dict.get(c_feat, 0.0)
            bounds = FEATURE_BOUNDS.get(c_feat, {})
            if val < bounds.get("min", 0.0) or val > bounds.get("max", 1.0):
                warnings.append(f"Value for {c_feat} ({val:.4f}) is outside typical training bounds.")

        return ordered_vector, warnings, abstain_reasons
