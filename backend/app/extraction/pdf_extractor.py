"""
ThyroScreen PDF Extraction Engine.
Extracts clinical text and structured laboratory measurements from PDF reports.
Uses PyMuPDF (fitz) or pdfplumber if available, with built-in regex fallbacks.
"""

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


# More specific aliases must come first so "T4 Uptake" is not captured as TT4/T4.
LAB_SYNONYMS: Dict[str, List[str]] = {
    "TSH": [
        r"thyroid\s+stimulating\s+hormone",
        r"\bthyrotropin\b",
        r"\bs-tsh\b",
        r"\btsh\b",
    ],
    "FT4": [
        r"free\s+thyroxine(?!\s+index)",
        r"free\s+t4(?!\s+index)",
        r"\bft4\b",
    ],
    "TT4": [
        r"total\s+thyroxine",
        r"total\s+t4",
        r"\btt4\b",
        r"\bs-t4\b",
        r"\bt4\b(?!\s*uptake)(?!u)",
    ],
    "T3": [
        r"total\s+triiodothyronine",
        r"\btriiodothyronine\b",
        r"total\s+t3",
        r"\bs-t3\b",
        r"\bt3\b",
    ],
    "T4U": [
        r"t4\s+uptake",
        r"thyroxine\s+uptake",
        r"\bt4u\b",
    ],
    "FTI": [
        r"free\s+thyroxine\s+index",
        r"\bfti\b",
        r"\bt7\b",
    ],
}

LAB_PARSE_ORDER = ["TSH", "FT4", "T4U", "FTI", "TT4", "T3"]

NUM_PATTERN = r"([<>]?\s*\d+(?:\.\d+)?)"
UNIT_PATTERN = (
    r"(mIU\/L|uIU\/mL|µIU\/mL|uIU\/L|µIU\/L|ng\/dL|ng\/mL|"
    r"ug\/dL|µg\/dL|pmol\/L|nmol\/L|mg\/dL|ratio|index|%)"
)


class PDFExtractor:
    def __init__(self):
        self.version = "1.0.0"

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract text page by page with layout coordinates if possible."""
        pages_content = []

        if PYMUPDF_AVAILABLE:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text") or ""
                if not text.strip():
                    words = page.get_text("words") or []
                    text = " ".join(w[4] for w in words if len(w) > 4)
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
            pages_content.append({
                "page_number": 1,
                "text": self._extract_text_from_pdf_bytes(pdf_path),
                "method": "pdf_literals"
            })

        return pages_content

    def _extract_text_from_pdf_bytes(self, pdf_path: str) -> str:
        """Decode PDF string literals when PyMuPDF/pdfplumber are not installed."""
        try:
            with open(pdf_path, "rb") as f:
                raw = f.read()
        except OSError as e:
            return f"Error reading file: {e}"

        try:
            content = raw.decode("latin-1", errors="ignore")
        except Exception:
            content = ""

        strings = re.findall(r"\((?:\\.|[^\\)])*\)", content)
        lines = []
        for token in strings:
            inner = token[1:-1]
            inner = inner.replace(r"\n", "\n").replace(r"\r", "").replace(r"\t", " ")
            inner = inner.replace(r"\(", "(").replace(r"\)", ")")
            inner = re.sub(r"\\(\d{1,3})", lambda m: chr(int(m.group(1), 8) % 256), inner)
            inner = inner.strip()
            if inner:
                lines.append(inner)
        return "\n".join(lines) if lines else content

    def parse_measurements(self, pages_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scan extracted page text for lab values, units, reference intervals, and flags."""
        measurements: List[Dict[str, Any]] = []
        seen = set()

        for page in pages_content:
            page_text = page.get("text") or ""
            page_number = page.get("page_number", 1)
            found = self._parse_page_text(page_text, page_number)
            for item in found:
                key = item["canonical_name"]
                if key in seen:
                    continue
                seen.add(key)
                measurements.append(item)

        return measurements

    def _parse_page_text(self, page_text: str, page_number: int) -> List[Dict[str, Any]]:
        measurements: List[Dict[str, Any]] = []
        text = page_text.replace("\u00a0", " ")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        haystack = "\n".join(lines)

        age_match = re.search(
            r"\bAge\b\s*(?:\/\s*Sex)?[^0-9]{0,24}(\d{1,3})",
            haystack,
            re.IGNORECASE,
        )
        if age_match:
            age_val = int(age_match.group(1))
            measurements.append(self._item(
                canonical_name="Age",
                raw_test_name="Age",
                num_val=float(age_val),
                raw_val=str(age_val),
                unit="years",
                ref_range=None,
                flag="normal",
                page_number=page_number,
                snippet=age_match.group(0)[:120],
            ))

        sex_match = re.search(
            r"(?:Sex|Gender)\s*[:/]?\s*(Male|Female|\bM\b|\bF\b)",
            haystack,
            re.IGNORECASE,
        )
        if not sex_match:
            sex_match = re.search(r"\d{1,3}\s*Y\s*/\s*(Male|Female)", haystack, re.IGNORECASE)
        if sex_match:
            sex_val = sex_match.group(1).upper()
            measurements.append(self._item(
                canonical_name="Sex",
                raw_test_name="Sex",
                num_val=1.0 if sex_val.startswith("M") else 0.0,
                raw_val=sex_val,
                unit="",
                ref_range=None,
                flag="normal",
                page_number=page_number,
                snippet=sex_match.group(0)[:120],
            ))

        binary_features = {
            "On_thyroxine": r"(?:\[(?:X|x| )\]\s*)?On[_\s-]?thyroxine",
            "Query_hypothyroid": r"(?:\[(?:X|x| )\]\s*)?Query[_\s-]?hypothyroid",
            "Query_hyperthyroid": r"(?:\[(?:X|x| )\]\s*)?Query[_\s-]?hyperthyroid",
        }
        for bin_feat, name_pat in binary_features.items():
            bin_match = re.search(
                rf"({name_pat})[:\s]*(Yes|No|X|\[X\]|\[\s*\])?",
                haystack,
                re.IGNORECASE,
            )
            if not bin_match:
                continue
            raw_token = (bin_match.group(2) or "").upper()
            prefix = bin_match.group(1)
            checked = raw_token in {"YES", "X", "[X]"} or (
                prefix.strip().startswith("[") and "X" in prefix.upper()[:4]
            )
            measurements.append(self._item(
                canonical_name=bin_feat,
                raw_test_name=bin_feat,
                num_val=1.0 if checked else 0.0,
                raw_val="Yes" if checked else "No",
                unit="",
                ref_range=None,
                flag="normal",
                page_number=page_number,
                snippet=bin_match.group(0)[:120],
            ))

        for canonical_test in LAB_PARSE_ORDER:
            if any(m["canonical_name"] == canonical_test for m in measurements):
                continue
            parsed = self._extract_lab(canonical_test, haystack, page_number)
            if parsed:
                measurements.append(parsed)

        return measurements

    def _extract_lab(self, canonical_test: str, text: str, page_number: int) -> Optional[Dict[str, Any]]:
        for pat in LAB_SYNONYMS[canonical_test]:
            match = re.search(pat, text, re.IGNORECASE)
            if not match:
                continue
            after_test = text[match.end():match.end() + 220]
            val_match = re.search(
                r"[\s\)\(:|=,;-]*" + NUM_PATTERN + r"\s*" + UNIT_PATTERN + r"?",
                after_test,
                re.IGNORECASE,
            )
            if not val_match:
                continue

            raw_val = val_match.group(1).strip()
            raw_unit = val_match.group(2) or ""
            try:
                clean_num_str = re.sub(r"[^\d.]", "", raw_val)
                num_val = float(clean_num_str) if clean_num_str else None
            except ValueError:
                num_val = None
            if num_val is None:
                continue

            window = after_test[:220]
            ref_match = re.search(
                r"(\d+(?:\.\d+)?)\s*(?:[-–]|to)\s*(\d+(?:\.\d+)?)",
                window,
                re.IGNORECASE,
            )
            ref_range = None
            if ref_match:
                low = float(ref_match.group(1))
                high = float(ref_match.group(2))
                # Ignore if the "range" is actually value + something else identical
                if high >= low:
                    ref_range = {"low": low, "high": high}

            flag = "normal"
            if ref_range:
                if num_val < ref_range["low"]:
                    flag = "low"
                elif num_val > ref_range["high"]:
                    flag = "high"

            snippet = (match.group(0) + after_test[:80]).replace("\n", " ")[:120]
            return self._item(
                canonical_name=canonical_test,
                raw_test_name=match.group(0),
                num_val=num_val,
                raw_val=raw_val,
                unit=raw_unit.strip() if raw_unit else "standard",
                ref_range=ref_range,
                flag=flag,
                page_number=page_number,
                snippet=snippet,
            )
        return None

    def _item(
        self,
        canonical_name: str,
        raw_test_name: str,
        num_val: float,
        raw_val: str,
        unit: str,
        ref_range: Optional[Dict[str, float]],
        flag: str,
        page_number: int,
        snippet: str,
    ) -> Dict[str, Any]:
        return {
            "canonical_name": canonical_name,
            "raw_test_name": raw_test_name,
            "numeric_value": num_val,
            "raw_value": raw_val,
            "unit": unit,
            "reference_range": ref_range,
            "flag": flag,
            "source_page": page_number,
            "evidence_snippet": snippet,
            "parser_confidence": 0.95,
            "user_verified": False,
        }
