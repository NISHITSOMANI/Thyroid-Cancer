import os
import random
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

# Directory to store generated PDFs
OUTPUT_DIR = r"l:/sem7 GP/Data/test_reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Sample lab values ranges
LAB_RANGES = {
    "TSH": (0.4, 4.0),
    "TT4": (4.8, 11.6),
    "T3": (0.8, 2.0),
    "T4U": (0.8, 1.3),
    "FTI": (5, 12),
}

# Binary checkbox names
CHECKBOXES = [
    "On thyroxine",
    "Query hypothyroid",
    "Query hyperthyroid",
]

def random_value(range_tuple):
    low, high = range_tuple
    return round(random.uniform(low, high), 2)

def lab_units(lab_name: str) -> str:
    return {
        "TSH": "mIU/L",
        "TT4": "ug/dL",
        "T3": "ng/mL",
        "T4U": "ratio",
        "FTI": "index",
    }.get(lab_name, "")

def generate_pdf(index: int):
    age = random.randint(18, 80)
    sex = random.choice(["Male", "Female"])  # Gender
    labs = {name: random_value(rng) for name, rng in LAB_RANGES.items()}
    checkbox_status = {name: random.choice(["Yes", "No"]) for name in CHECKBOXES}

    file_name = f"report_{index:02d}_sample.pdf"
    path = os.path.join(OUTPUT_DIR, file_name)
    c = canvas.Canvas(path, pagesize=LETTER)
    text = c.beginText(50, 750)
    text.setFont("Helvetica", 12)
    text.textLine(f"Age: {age} years")
    text.textLine(f"Sex: {sex}")
    text.textLine("")
    for lab, value in labs.items():
        text.textLine(f"{lab}: {value} {lab_units(lab)}")
    text.textLine("")
    for name, status in checkbox_status.items():
        box = "[X]" if status == "Yes" else "[ ]"
        text.textLine(f"{box} {name}")
    c.drawText(text)
    c.showPage()
    c.save()
    print(f"Generated {path}")

if __name__ == "__main__":
    for i in range(1, 16):
        generate_pdf(i)
