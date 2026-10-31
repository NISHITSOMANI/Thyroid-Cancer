# ThyroScreen — End-to-End Execution Guide

Welcome to **ThyroScreen**, an explainable thyroid screening research prototype and MLOps system built according to the [ThyroScreen End-to-End System Architecture](file:///l:/sem7%20GP/ThyroScreen_End_to_End_Architecture.md).

---

## 🚀 Quick Start Guide

### Step 1: Install Dependencies
Open your PowerShell / Terminal inside `l:\sem7 GP`:
```bash
pip install -r requirements.txt
```
*(If you have an NVIDIA GPU with CUDA, install PyTorch with CUDA via `pip install torch --index-url https://download.pytorch.org/whl/cu118` or `cu121`)*.

---

### Step 2: Train the Model on GPU / CPU (Single Command)
Run the automated training and model selection pipeline:
```bash
python ml/train_gpu.py
```

#### What happens during training:
1. Automatically loads `Data/thyroid.dat` or `Data/thyroid+disease/ann-train.data`.
2. Verifies data integrity with SHA-256 fingerprinting.
3. Splits into Stratified Train, Validation, and Locked Held-Out Test sets.
4. Scales features strictly inside training folds to prevent data leakage.
5. Trains baseline estimators:
   - **Majority-Class Baseline**
   - **Logistic Regression** (class-weighted)
   - **Random Forest** (class-weighted)
   - **Gradient Boosting**
   - **PyTorch GPU Neural Network (MLP)** with CUDA acceleration, BatchNorm, Dropout, and Early Stopping.
6. Automatically selects the winning candidate by **Validation Macro F1**.
7. Packages the production artifact bundle into `artifacts/`:
   - Active model weights (`.pt` or `.joblib`)
   - Preprocessing scaler (`scaler.joblib`)
   - Deployment manifest & MLOps records (`model_manifest.json`)
   - SHA-256 integrity checksums.

---

### Step 3: Start the FastAPI Backend
```bash
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
The API will be available at: `http://localhost:8000`  
Interactive Swagger Docs: `http://localhost:8000/docs`

---

### Step 4: Open the Frontend Web Application
Simply open `frontend/index.html` in your browser (or use VS Code Live Server / python http.server):
```bash
python -m http.server 3000 --directory frontend
```
Navigate to: `http://localhost:3000`

---

## 🔬 System Workflow

1. **PDF Ingestion & Extraction**:
   - Upload any lab PDF report via drag-and-drop.
   - The engine automatically extracts TSH, Total T4 (TT4), Free T4 (FT4), T3, T4U, and FTI along with units and reference ranges.
2. **Human-in-the-Loop Verification**:
   - Extracted values are displayed in an editable table.
   - Enter patient demographic context (Age, Sex, Medication flags).
3. **Screening & Inference**:
   - The mapper translates lab data to the 21-feature schema and tests for Out-of-Distribution (OOD) bounds.
   - The active model produces calibrated probabilities (Normal, Hypothyroid, Hyperthyroid), uncertainty entropy, and top feature contributions.
4. **Researcher MLOps Dashboard**:
   - View real-time training loss curves, CV fold comparisons, and model leaderboards directly rendered from structured records.
