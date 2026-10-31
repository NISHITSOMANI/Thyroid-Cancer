"""
Synthetic Thyroid Lab Report PDF & Text Generator.
Generates 15 diverse clinical lab reports across:
1. Normal (Euthyroid)
2. Primary Hypothyroidism (High TSH, Low FT4/TT4)
3. Subclinical Hypothyroidism (Mildly elevated TSH, Normal T4)
4. Hyperthyroidism / Graves' (Very low TSH, High T3/T4)
5. Borderline & Out-of-Distribution cases

Formats supported:
- Pure PDF (via PyMuPDF or ReportLab if installed)
- Formatted Text Lab Reports (.txt and minimal standard PDFs)
"""

import os
import random
import time
from typing import Dict, Any, List

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


LAB_PROFILES = [
    # 1. Normal Euthyroid Cases
    {"category": "Normal", "tsh": (0.8, 3.2), "tt4": (6.5, 10.5), "t3": (1.1, 1.8), "t4u": (0.85, 1.15), "fti": (7.0, 11.0)},
    {"category": "Normal", "tsh": (1.2, 2.5), "tt4": (7.0, 9.8), "t3": (1.2, 1.9), "t4u": (0.90, 1.10), "fti": (8.0, 10.5)},
    {"category": "Normal", "tsh": (0.5, 1.8), "tt4": (8.0, 11.2), "t3": (1.3, 2.1), "t4u": (0.95, 1.20), "fti": (8.5, 11.5)},
    {"category": "Normal", "tsh": (2.1, 3.8), "tt4": (5.8, 8.5), "t3": (0.9, 1.5), "t4u": (0.80, 1.05), "fti": (6.8, 9.5)},

    # 2. Overt Hypothyroidism
    {"category": "Hypothyroid", "tsh": (12.5, 45.0), "tt4": (1.5, 4.2), "t3": (0.3, 0.7), "t4u": (0.65, 0.85), "fti": (2.0, 5.0)},
    {"category": "Hypothyroid", "tsh": (8.5, 25.0), "tt4": (2.8, 4.9), "t3": (0.4, 0.8), "t4u": (0.70, 0.90), "fti": (3.2, 5.5)},
    {"category": "Hypothyroid", "tsh": (35.0, 80.0), "tt4": (0.8, 2.5), "t3": (0.2, 0.5), "t4u": (0.60, 0.80), "fti": (1.2, 3.5)},

    # 3. Subclinical Hypothyroidism
    {"category": "Hypothyroid_Subclinical", "tsh": (5.5, 9.8), "tt4": (5.2, 8.0), "t3": (0.9, 1.4), "t4u": (0.85, 1.05), "fti": (6.0, 8.5)},
    {"category": "Hypothyroid_Subclinical", "tsh": (6.2, 8.8), "tt4": (5.5, 7.8), "t3": (1.0, 1.5), "t4u": (0.88, 1.08), "fti": (6.2, 8.2)},

    # 4. Hyperthyroidism / Thyrotoxicosis
    {"category": "Hyperthyroid", "tsh": (0.01, 0.05), "tt4": (14.5, 24.0), "t3": (3.2, 6.5), "t4u": (1.25, 1.65), "fti": (15.0, 25.0)},
    {"category": "Hyperthyroid", "tsh": (0.005, 0.02), "tt4": (16.0, 28.0), "t3": (4.0, 8.2), "t4u": (1.30, 1.80), "fti": (18.0, 30.0)},
    {"category": "Hyperthyroid", "tsh": (0.02, 0.08), "tt4": (13.5, 19.5), "t3": (2.8, 5.0), "t4u": (1.20, 1.55), "fti": (14.0, 22.0)},

    # 5. Borderline & Special Layout Profiles
    {"category": "Normal_Borderline", "tsh": (4.05, 4.45), "tt4": (5.5, 7.0), "t3": (1.0, 1.3), "t4u": (0.90, 1.10), "fti": (6.5, 8.0)},
    {"category": "Hyperthyroid_Early", "tsh": (0.10, 0.25), "tt4": (12.2, 14.8), "t3": (2.2, 3.1), "t4u": (1.15, 1.35), "fti": (12.5, 16.0)},
    {"category": "Normal_Elderly", "tsh": (3.2, 4.6), "tt4": (6.0, 9.0), "t3": (0.9, 1.4), "t4u": (0.85, 1.05), "fti": (7.0, 9.8)},
]

LAB_NAMES = [
    "METROPOLIS CLINICAL PATHOLOGY LABS",
    "QUEST DIAGNOSTICS ENDOCRINOLOGY CENTER",
    "APOLLO ADVANCED HEALTHCARE & BIOCHEMISTRY",
    "MAYO CLINIC ENDOCRINE TESTING SERVICES",
    "LAL PATHLABS CLINICAL REFERENCE LABORATORY"
]


def generate_report_text(report_id: int, profile: Dict[str, Any]) -> str:
    """Generate professional, layout-realistic thyroid laboratory report text."""
    lab_name = random.choice(LAB_NAMES)
    patient_id = f"PAT-{random.randint(100000, 999999)}"
    age = random.randint(22, 78)
    sex = random.choice(["Female", "Male"])
    date_str = time.strftime("%d-%b-%Y")

    tsh = round(random.uniform(profile["tsh"][0], profile["tsh"][1]), 3)
    tt4 = round(random.uniform(profile["tt4"][0], profile["tt4"][1]), 2)
    t3 = round(random.uniform(profile["t3"][0], profile["t3"][1]), 2)
    t4u = round(random.uniform(profile["t4u"][0], profile["t4u"][1]), 2)
    fti = round(random.uniform(profile["fti"][0], profile["fti"][1]), 2)

    # Reference intervals
    tsh_ref = "0.40 - 4.00"
    tt4_ref = "4.8 - 11.6"
    t3_ref = "0.8 - 2.0"
    t4u_ref = "0.8 - 1.3"
    fti_ref = "5.0 - 12.0"

    tsh_flag = "HIGH" if tsh > 4.0 else ("LOW" if tsh < 0.4 else "NORMAL")
    tt4_flag = "HIGH" if tt4 > 11.6 else ("LOW" if tt4 < 4.8 else "NORMAL")
    t3_flag = "HIGH" if t3 > 2.0 else ("LOW" if t3 < 0.8 else "NORMAL")
    t4u_flag = "HIGH" if t4u > 1.3 else ("LOW" if t4u < 0.8 else "NORMAL")
    fti_flag = "HIGH" if fti > 12.0 else ("LOW" if fti < 5.0 else "NORMAL")

    lines = [
        f"================================================================================",
        f"                     {lab_name}                                                 ",
        f"                      COMPREHENSIVE THYROID PANEL                               ",
        f"================================================================================",
        f"Patient ID:    {patient_id:<20} Report No:     THY-{report_id:03d}             ",
        f"Patient Name:  Anonymous Subject {report_id:02d}      Age / Sex:     {age} Y / {sex}  ",
        f"Collection:    {date_str} 08:30 AM             Status:        Final Verified    ",
        f"--------------------------------------------------------------------------------",
        f"TEST NAME                      VALUE       UNIT        REFERENCE RANGE   FLAG   ",
        f"--------------------------------------------------------------------------------",
        f"Thyroid Stimulating Hormone (TSH)  {tsh:<8.3f}   mIU/L       {tsh_ref:<15}   {tsh_flag}",
        f"Total Thyroxine (TT4)              {tt4:<8.2f}   ug/dL       {tt4_ref:<15}   {tt4_flag}",
        f"Total Triiodothyronine (T3)        {t3:<8.2f}   ng/mL       {t3_ref:<15}   {t3_flag}",
        f"T4 Uptake (T4U)                    {t4u:<8.2f}   ratio       {t4u_ref:<15}   {t4u_flag}",
        f"Free Thyroxine Index (FTI)         {fti:<8.2f}   index       {fti_ref:<15}   {fti_flag}",
        f"--------------------------------------------------------------------------------",
        f"Clinical Category Target: {profile['category']}                                 ",
        f"Methodology: Electrochemiluminescence Immunoassay (ECLIA)                       ",
        f"Reviewing Pathologist: Dr. E. Vance, MD (FCAP)                                  ",
        f"Disclaimer: Not a stand-alone diagnostic document. Interpret clinically.        ",
        f"================================================================================",
    ]
    return "\n".join(lines)


def create_minimal_pdf_from_text(text: str, output_path: str):
    """
    Creates a clean PDF file containing the formatted report text.
    Uses PyMuPDF if available, otherwise generates a standard compliant PDF byte stream.
    """
    if PYMUPDF_AVAILABLE:
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)  # Standard Letter 8.5 x 11
        # Insert text block
        page.insert_text((40, 50), text, fontsize=9.5, fontname="courier")
        doc.save(output_path)
        doc.close()
    else:
        # Minimal standard 1-page PDF writer fallback without external dependencies
        lines = text.split("\n")
        pdf_stream = []
        pdf_stream.append("%PDF-1.4")
        pdf_stream.append("1 0 obj <</Type /Catalog /Pages 2 0 R>> endobj")
        pdf_stream.append("2 0 obj <</Type /Pages /Kids [3 0 R] /Count 1>> endobj")
        pdf_stream.append("3 0 obj <</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R>> endobj")
        pdf_stream.append("4 0 obj <</Type /Font /Subtype /Type1 /BaseFont /Courier>> endobj")

        stream_body = "BT /F1 9 Tf 36 750 Td 12 TL\n"
        for l in lines:
            safe_line = l.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_body += f"({safe_line}) '\n"
        stream_body += "ET"

        stream_len = len(stream_body.encode("latin-1"))
        pdf_stream.append(f"5 0 obj <</Length {stream_len}>> stream\n{stream_body}\nendstream\nendobj")

        xref_pos = sum(len(o) + 1 for o in pdf_stream)
        pdf_stream.append(f"xref\n0 6\n0000000000 65535 f \n0000000010 00000 n \n0000000060 00000 n \n0000000117 00000 n \n0000000228 00000 n \n0000000295 00000 n ")
        pdf_stream.append(f"trailer <</Size 6 /Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF")

        with open(output_path, "wb") as f:
            f.write("\n".join(pdf_stream).encode("latin-1"))


def main():
    output_dir = os.path.join("Data", "test_reports")
    os.makedirs(output_dir, exist_ok=True)

    print("=================================================================")
    print("      ThyroScreen Synthetic Test Lab Report Generator            ")
    print("=================================================================")
    print(f"Generating 15 diverse laboratory reports into: '{output_dir}'\n")

    summary = []
    for idx, profile in enumerate(LAB_PROFILES, start=1):
        filename_pdf = f"report_{idx:02d}_{profile['category'].lower()}.pdf"
        filepath_pdf = os.path.join(output_dir, filename_pdf)

        filename_txt = f"report_{idx:02d}_{profile['category'].lower()}.txt"
        filepath_txt = os.path.join(output_dir, filename_txt)

        report_content = generate_report_text(idx, profile)

        # Save both PDF and TXT for convenience
        with open(filepath_txt, "w", encoding="utf-8") as f:
            f.write(report_content)

        create_minimal_pdf_from_text(report_content, filepath_pdf)

        summary.append({
            "id": idx,
            "category": profile["category"],
            "pdf_file": filename_pdf
        })
        print(f"[{idx:02d}/15] Created: {filename_pdf}  (Expected Class: {profile['category']})")

    print(f"\nSuccessfully generated 15 test reports in {output_dir}/!")
    print("You can upload any of these PDFs via the ThyroScreen Web UI to test layout parsing and screening inference.")


if __name__ == "__main__":
    main()
