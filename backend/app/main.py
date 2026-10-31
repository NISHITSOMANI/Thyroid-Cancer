"""
ThyroScreen FastAPI Application.
Exposes full REST API for:
- PDF upload & layout parsing
- Verification / human-in-the-loop editing
- Screening inference & uncertainty scoring
- MLOps experiment tracking, leaderboard, and training curves
"""

import os
import sys
import hashlib
import json
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
root_dir = os.path.dirname(backend_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from backend.app.extraction.pdf_extractor import PDFExtractor
from backend.app.feature_mapping.mapper import FeatureMapper
from backend.app.inference.engine import InferenceEngine
from backend.app.db.storage import (
    save_report,
    save_measurements,
    get_measurements_for_report,
    record_screening,
    get_db_connection
)

app = FastAPI(
    title="ThyroScreen API",
    description="Explainable Thyroid Screening Research Prototype API",
    version="1.0.0"
)

# CORS enabled for React / Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

extractor = PDFExtractor()
inference_engine = InferenceEngine(artifacts_dir="artifacts")


# ----------------- Request / Response Models ----------------- #

class MeasurementItem(BaseModel):
    id: Optional[str] = None
    canonical_name: str
    raw_test_name: Optional[str] = None
    numeric_value: float
    unit: Optional[str] = "standard"
    reference_range: Optional[Dict[str, float]] = None
    flag: Optional[str] = "normal"
    source_page: Optional[int] = 1
    evidence_snippet: Optional[str] = ""
    parser_confidence: Optional[float] = 0.95
    user_verified: Optional[bool] = True


class UpdateExtractionsRequest(BaseModel):
    measurements: List[MeasurementItem]


class ScreeningRequest(BaseModel):
    report_id: Optional[str] = None
    clinical_context: Optional[Dict[str, Any]] = None
    measurements: Optional[List[MeasurementItem]] = None


# ----------------- API Endpoints ----------------- #

@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": inference_engine.is_loaded,
        "active_model": inference_engine.manifest.get("active_model_name") if inference_engine.manifest else None
    }


@app.post("/api/v1/reports")
async def upload_report(file: UploadFile = File(...)):
    """
    Accepts laboratory report PDF, saves securely to local uploads, and runs extraction.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    uploads_dir = os.path.join(root_dir, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    content = await file.read()
    file_sha256 = hashlib.sha256(content).hexdigest()
    save_path = os.path.join(uploads_dir, f"{file_sha256}.pdf")

    with open(save_path, "wb") as f:
        f.write(content)

    # 1. Register report in DB
    report_id = save_report(file.filename, file_sha256)

    # 2. Extract text & parse measurements
    pages_content = extractor.extract_text_from_pdf(save_path)
    extracted_measurements = extractor.parse_measurements(pages_content)

    # If parser didn't find anything (or scan was mock), provide guidance entries
    if not extracted_measurements:
        extracted_measurements = [
            {
                "canonical_name": "TSH",
                "raw_test_name": "Thyroid Stimulating Hormone",
                "numeric_value": 2.1,
                "unit": "mIU/L",
                "reference_range": {"low": 0.4, "high": 4.0},
                "flag": "normal",
                "source_page": 1,
                "evidence_snippet": "Default standard panel entry (Please confirm or edit)",
                "parser_confidence": 0.90,
                "user_verified": False
            }
        ]

    # 3. Persist extracted measurements
    save_measurements(report_id, extracted_measurements)

    return {
        "report_id": report_id,
        "filename": file.filename,
        "file_sha256": file_sha256,
        "status": "extraction_complete",
        "measurements_found": len(extracted_measurements)
    }


@app.get("/api/v1/reports/{report_id}/extractions")
def get_extractions(report_id: str):
    measurements = get_measurements_for_report(report_id)
    if not measurements:
        raise HTTPException(status_code=404, detail="No extractions found for this report.")
    return {
        "report_id": report_id,
        "measurements": measurements
    }


@app.patch("/api/v1/reports/{report_id}/extractions")
def update_extractions(report_id: str, payload: UpdateExtractionsRequest):
    """
    Human-in-the-loop verification endpoint. Allows user to confirm or correct measurements.
    """
    dict_measurements = [m.dict() for m in payload.measurements]
    for m in dict_measurements:
        m["user_verified"] = True
    save_measurements(report_id, dict_measurements)
    return {
        "report_id": report_id,
        "status": "updated_and_verified",
        "count": len(dict_measurements)
    }


@app.post("/api/v1/reports/{report_id}/screenings")
def create_screening(report_id: str, payload: ScreeningRequest):
    """
    Performs end-to-end schema mapping, OOD validation, and model inference.
    """
    # Reload active model if recently trained
    if not inference_engine.is_loaded:
        inference_engine.load_active_model()

    # 1. Fetch verified measurements
    if payload.measurements:
        measurements = [m.dict() for m in payload.measurements]
    else:
        measurements = get_measurements_for_report(report_id)

    if not measurements:
        raise HTTPException(status_code=400, detail="Cannot run screening: No extracted or verified measurements available.")

    clinical_ctx = payload.clinical_context or {}

    # 2. Map into 21-feature schema
    feature_vector, warnings, abstain_reasons = FeatureMapper.construct_feature_vector(measurements, clinical_ctx)

    if abstain_reasons:
        return {
            "status": "abstained",
            "abstain_reasons": abstain_reasons,
            "warnings": warnings,
            "disclaimer": "Clinical safety protocol: Model abstained due to missing or unsupported parameters."
        }

    # 3. Model Inference
    prediction_result = inference_engine.predict(feature_vector, measurements=measurements)

    # 4. Record audit in DB
    screening_id = record_screening(
        report_id=report_id,
        model_version=prediction_result.get("model_version", "unknown"),
        predicted_class=prediction_result.get("predicted_class_name", "unknown"),
        probabilities=prediction_result.get("probabilities", {}),
        warnings=warnings,
        uncertainty=prediction_result.get("uncertainty_score", 0.0)
    )

    prediction_result["screening_id"] = screening_id
    prediction_result["warnings"] = warnings
    prediction_result["disclaimer"] = (
        "ThyroScreen is an educational and research prototype, NOT a diagnostic medical device. "
        "Predictions indicate statistical classification patterns from research datasets. Consult a licensed clinician."
    )

    return prediction_result


@app.get("/api/v1/experiments")
def get_experiments():
    """Returns training run metadata, CV metrics, and leaderboard for researcher dashboard."""
    manifest_path = os.path.join(root_dir, "artifacts", "model_manifest.json")
    if not os.path.exists(manifest_path):
        return {
            "status": "no_runs_recorded",
            "message": "No training runs yet. Run 'python ml/train_gpu.py' to generate model artifacts.",
            "leaderboard": [],
            "learning_curves": []
        }

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    return {
        "status": "active",
        "active_model": manifest.get("active_model_name"),
        "sha256": manifest.get("sha256"),
        "promoted_at": manifest.get("promoted_at"),
        "provenance": manifest.get("provenance"),
        "val_metrics": manifest.get("val_metrics"),
        "test_metrics": manifest.get("test_metrics"),
        "leaderboard": manifest.get("leaderboard", []),
        "learning_curves": manifest.get("learning_curves", [])
    }


@app.get("/api/v1/dashboard/summary")
def get_dashboard_summary():
    """Returns application metrics: total reports, screenings, and model status."""
    conn = get_db_connection()
    report_count = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    screening_count = conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
    conn.close()

    return {
        "total_reports_processed": report_count,
        "total_screenings_performed": screening_count,
        "model_loaded": inference_engine.is_loaded,
        "active_model": inference_engine.manifest.get("active_model_name") if inference_engine.manifest else "None (Pending Training)"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
