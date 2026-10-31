"""
ThyroScreen PDF Extraction Engine.
Extracts clinical text and structured laboratory measurements from PDF reports.
Uses PyMuPDF (fitz) or pdfplumber if available, with built-in regex fallbacks and sample generation.
"""

import os
import re
from typing import List, Dict, Any, Optional

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False


# Canonical laboratory aliases for thyroid tests
LAB_SYNONYMS: Dict[str, List[str]] = {
    "TSH": [
        r"\btsh\b",
        r"\bthyroid\s+stimulating\s+hormone\b",
        r"\bthyrotropin\b",
        r"\bs-tsh\b"
    ],
    "T3": [
        r"\bt3\b",
        r"\btriiodothyronine\b",
        r"\btotal\s+t3\b",
        r"\bs-t3\b"
    ],
    "TT4": [
        r"\btt4\b",
        r"\btotal\s+t4\b",
        r"\btotal\s+thyroxine\b",
        r"\bt4\b",
        r"\bs-t4\b"
    ],
    "FT4": [
        r"\bft4\b",
        r"\bfree\s+t4\b",
        r"\bfree\s+thyroxine\b"
    ],
    "T4U": [
        r"\bt4u\b",
        r"\bt4\s+uptake\b",
        r"\bthyroxine\s+uptake\b"
    ],
    "FTI": [
        r"\bfti\b",
        r"\bfree\s+thyroxine\s+index\b",
        r"\bt7\b"
    ]
}


class PDFExtractor:
    def __init__(self):
        self.version = "1.0.0"

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract text page by page with layout coordinates if possible.
        """
        pages_content = []

        if PYMUPDF_AVAILABLE:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text")
                pages_content.append({
                    "page_number": page_num + 1,
                    "text": text,
                    "method": "pymupdf"
                })
            doc.close()
        elif PDFPLUMBER_AVAILABLE:
            with pdfplumber.open(pdf_path) as pdf:
                for idx, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    pages_content.append({
                        "page_number": idx + 1,
                        "text": text,
                        "method": "pdfplumber"
                    })
        else:
            # Fallback text file reading if given a text dump or plain report
            try:
                with open(pdf_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                pages_content.append({
                    "page_number": 1,
                    "text": content,
                    "method": "raw_stream"
                })
            except Exception as e:
                pages_content.append({
                    "page_number": 1,
                    "text": f"Error reading file: {str(e)}",
                    "method": "error"
                })

        return pages_content

    def parse_measurements(self, pages_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Scan extracted page text for clinical lab values, units, reference intervals, and flags.
        """
        measurements: List[Dict[str, Any]] = []

        # Number pattern: matches ints, decimals e.g., 2.1, 0.05, 14.2
        num_pattern = r"([<>]?\s*\d+(?:\.\d+)?)"
        # Unit pattern: mIU/L, uIU/mL, ng/dL, ug/dL, pmol/L, nmol/L, %
        unit_pattern = r"(mIU\/L|uIU\/mL|µIU\/mL|ng\/dL|ug\/dL|µg\/dL|pmol\/L|nmol\/L|mg\/dL|%)?"
        # Range pattern: e.g. (0.4 - 4.0) or 0.4 - 4.0 or 0.35 to 4.94
        range_pattern = r"(?:[\(\[]\s*(\d+(?:\.\d+)?)\s*[-–toTO]+\s*(\d+(?:\.\d+)?)\s*[\)\]])?"

        for page in pages_content:
            page_text = page["text"]
            lines = page_text.split("\n")

            for line in lines:
                line_clean = line.strip()
                if not line_clean:
                    continue

                for canonical_test, patterns in LAB_SYNONYMS.items():
                    for pat in patterns:
                        match = re.search(pat, line_clean, re.IGNORECASE)
                        if match:
                            # Found test name, look for numbers in the line
                            after_test = line_clean[match.end():]
                            val_match = re.search(r"[:\s=]*" + num_pattern + r"\s*" + unit_pattern, after_test, re.IGNORECASE)
                            if val_match:
                                raw_val = val_match.group(1).strip()
                                raw_unit = val_match.group(2) or ""

                                # Clean raw numeric value
                                num_val = None
                                try:
                                    clean_num_str = re.sub(r"[^\d.]", "", raw_val)
                                    if clean_num_str:
                                        num_val = float(clean_num_str)
                                raid = True
                                except ValueError:
                                    num_val = None

                                # Search for reference range
                                ref_match = re.search(r"(\d+(?:\.\d+)?)\s*[-–toTO]+\s*(\d+(?:\.\d+)?)", after_test)
                                ref_range = None
                                if ref_match:
                                    ref_range = {
                                        "low": float(ref_match.group(1)),
                                        "high": float(ref_match.group(2))
                                    }

                                # Determine flag (low, normal, high)
                                flag = "normal"
                                if num_val is not None and ref_range:
                                    if num_val < ref_range["low"]:
                                        flag = "low"
                                    elif num_val > ref_range["high"]:
                                        flag = "high"

                                # Check if already captured this test with higher confidence
                                already_exists = any(m["canonical_name"] == canonical_test for m in measurements)
                                if not already_exists and num_val is not None:
                                    measurements.append({
                                        "canonical_name": canonical_test,
                                        "raw_test_name": match.group(0),
                                        "numeric_value": num_val,
                                        "raw_value": raw_val,
                                        "unit": raw_unit.strip() if raw_unit else "standard",
                                        "reference_range": ref_range,
                                        "flag": flag,
                                        "source_page": page["page_number"],
                                        "evidence_snippet": line_clean[:120],
                                        "parser_confidence": 0.95,
                                        "user_verified": False
                                    })
                            break

        return measurements
