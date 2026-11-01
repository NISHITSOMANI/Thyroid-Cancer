"""
ThyroScreen Database Models & SQLite Storage.
Stores reports, extraction jobs, measurements, prediction audits, and training experiment records.
"""

import os
import json
import sqlite3
import uuid
import time
from typing import Dict, Any, List, Optional

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DB_PATH = os.path.join(_ROOT_DIR, "thyroscreen.db")


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        file_sha256 TEXT NOT NULL,
        status TEXT NOT NULL,
        uploaded_at REAL NOT NULL
    )
    """)

    # 2. Extracted measurements table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS extracted_measurements (
        id TEXT PRIMARY KEY,
        report_id TEXT NOT NULL,
        canonical_name TEXT NOT NULL,
        raw_test_name TEXT,
        numeric_value REAL,
        unit TEXT,
        reference_range_json TEXT,
        flag TEXT,
        source_page INTEGER,
        evidence_snippet TEXT,
        parser_confidence REAL,
        user_verified INTEGER DEFAULT 0,
        FOREIGN KEY (report_id) REFERENCES reports (id)
    )
    """)

    # 3. Screenings & Prediction audit table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS screenings (
        id TEXT PRIMARY KEY,
        report_id TEXT,
        model_version TEXT NOT NULL,
        predicted_class TEXT NOT NULL,
        probabilities_json TEXT NOT NULL,
        warnings_json TEXT NOT NULL,
        uncertainty_score REAL,
        created_at REAL NOT NULL
    )
    """)

    # 4. Training runs and experiment records table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS training_runs (
        id TEXT PRIMARY KEY,
        model_name TEXT NOT NULL,
        dataset_source TEXT NOT NULL,
        macro_f1 REAL NOT NULL,
        balanced_accuracy REAL NOT NULL,
        metrics_json TEXT NOT NULL,
        created_at REAL NOT NULL
    )
    """)

    conn.commit()
    conn.close()


def save_report(filename: str, sha256_hash: str) -> str:
    report_id = str(uuid.uuid4())
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO reports (id, filename, file_sha256, status, uploaded_at) VALUES (?, ?, ?, ?, ?)",
        (report_id, filename, sha256_hash, "ready_for_review", time.time())
    )
    conn.commit()
    conn.close()
    return report_id


def save_measurements(report_id: str, measurements: List[Dict[str, Any]]):
    conn = get_db_connection()
    # Delete existing if updating
    conn.execute("DELETE FROM extracted_measurements WHERE report_id = ?", (report_id,))

    for m in measurements:
        m_id = str(uuid.uuid4())
        ref_json = json.dumps(m.get("reference_range")) if m.get("reference_range") else None
        conn.execute("""
            INSERT INTO extracted_measurements 
            (id, report_id, canonical_name, raw_test_name, numeric_value, unit, reference_range_json, flag, source_page, evidence_snippet, parser_confidence, user_verified)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            m_id,
            report_id,
            m["canonical_name"],
            m.get("raw_test_name", m["canonical_name"]),
            m.get("numeric_value"),
            m.get("unit", "standard"),
            ref_json,
            m.get("flag", "normal"),
            m.get("source_page", 1),
            m.get("evidence_snippet", ""),
            m.get("parser_confidence", 0.95),
            1 if m.get("user_verified") else 0
        ))
    conn.commit()
    conn.close()


def get_measurements_for_report(report_id: str) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM extracted_measurements WHERE report_id = ?", (report_id,)).fetchall()
    conn.close()

    results = []
    for r in rows:
        results.append({
            "id": r["id"],
            "canonical_name": r["canonical_name"],
            "raw_test_name": r["raw_test_name"],
            "numeric_value": r["numeric_value"],
            "unit": r["unit"],
            "reference_range": json.loads(r["reference_range_json"]) if r["reference_range_json"] else None,
            "flag": r["flag"],
            "source_page": r["source_page"],
            "evidence_snippet": r["evidence_snippet"],
            "parser_confidence": r["parser_confidence"],
            "user_verified": bool(r["user_verified"])
        })
    return results


def record_screening(report_id: Optional[str], model_version: str, predicted_class: str,
                     probabilities: Dict[str, float], warnings: List[str], uncertainty: float) -> str:
    screening_id = str(uuid.uuid4())
    conn = get_db_connection()
    conn.execute("""
        INSERT INTO screenings 
        (id, report_id, model_version, predicted_class, probabilities_json, warnings_json, uncertainty_score, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        screening_id,
        report_id,
        model_version,
        predicted_class,
        json.dumps(probabilities),
        json.dumps(warnings),
        uncertainty,
        time.time()
    ))
    conn.commit()
    conn.close()
    return screening_id


# Initialize on import
init_db()
