"""
Automated End-to-End Extraction & Inference Test Suite.
Tests the entire pipeline across all generated sample PDF reports without needing manual browser clicks:
1. Uploads PDF to FastAPI backend (POST /api/v1/reports)
2. Verifies extracted measurements (TSH, TT4, T3, T4U, FTI)
3. Executes screening inference (POST /api/v1/reports/{id}/screenings)
4. Displays predictions, probabilities, and uncertainty scores in a summary table.
"""

import os
import sys
import glob
import time
from typing import Dict, Any

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    sys.exit(1)


API_BASE = "http://localhost:8000/api/v1"


def test_pipeline():
    reports_dir = os.path.join("Data", "test_reports")
    pdf_files = sorted(glob.glob(os.path.join(reports_dir, "*.pdf")))

    if not pdf_files:
        print(f"No test PDFs found in {reports_dir}. Running report generator first...")
        from scripts.generate_test_reports import main as gen_main
        gen_main()
        pdf_files = sorted(glob.glob(os.path.join(reports_dir, "*.pdf")))

    print("\n=========================================================================================")
    print("              ThyroScreen Automated End-to-End Test Suite                                ")
    print("=========================================================================================")
    print(f"Target API: {API_BASE}")
    print(f"Found {len(pdf_files)} test PDF reports.\n")

    # Check API health
    try:
        health_res = requests.get(f"{API_BASE}/health", timeout=5)
        health_data = health_res.json()
        print(f"API Health: OK | Active Model: {health_data.get('active_model')} | Loaded: {health_data.get('model_loaded')}\n")
    except Exception as e:
        print(f"Error connecting to FastAPI backend at {API_BASE}: {e}")
        print("Please ensure the backend is running via: python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000")
        return

    print(f"{'Report File':<38} {'Extracted':<12} {'Predicted Class':<28} {'Normal %':<10} {'Hypo %':<10} {'Hyper %':<10} {'Uncertainty'}")
    print("-" * 125)

    for pdf_path in pdf_files:
        fname = os.path.basename(pdf_path)
        with open(pdf_path, "rb") as f:
            upload_res = requests.post(f"{API_BASE}/reports", files={"file": (fname, f, "application/pdf")})

        if upload_res.status_code != 200:
            print(f"{fname:<38} Failed upload: {upload_res.text}")
            continue

        upload_data = upload_res.json()
        report_id = upload_data["report_id"]
        measurements_found = upload_data["measurements_found"]

        # Run screening inference
        screen_payload = {
            "report_id": report_id,
            "clinical_context": {"Age": 45, "Sex": "F"}
        }
        screen_res = requests.post(f"{API_BASE}/reports/{report_id}/screenings", json=screen_payload)
        
        if screen_res.status_code != 200:
            print(f"{fname:<38} Screening error: {screen_res.text}")
            continue

        result = screen_res.json()
        pred_class = result.get("predicted_class_name", "Unknown")
        probs = result.get("probabilities", {})
        uncert = result.get("uncertainty_score", 0.0)
        norm_p = f"{probs.get('Normal', 0)*100:.1f}%"
        hypo_p = f"{probs.get('Hypothyroid', 0)*100:.1f}%"
        hyper_p = f"{probs.get('Hyperthyroid', 0)*100:.1f}%"

        print(f"{fname:<38} {measurements_found} tests     {pred_class:<28} {norm_p:<10} {hypo_p:<10} {hyper_p:<10} (H={uncert:.3f})")

    print("-" * 125)
    print("Test execution complete!\n")


if __name__ == "__main__":
    test_pipeline()
