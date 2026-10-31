# ThyroScreen — End-to-End System Architecture
## Explainable thyroid screening research prototype using an MLP and PDF laboratory-report extraction

**Document purpose:** implementation-ready architecture for a student Data Science project, covering data, training, evaluation, PDF ingestion, backend, UI, persistence, charts, deployment, security, monitoring, and project phases.

> **Important clinical limitation:** This system is a research/educational screening prototype, not a diagnostic device. A model cannot predict a patient's condition “perfectly.” It must communicate uncertainty, abstain when required inputs are missing or extraction is unreliable, and direct users to qualified clinicians. Dataset performance does not establish clinical validity.

---

# 1. Product goal and acceptance criteria

## Product goal

Build a web application that accepts a thyroid laboratory report PDF, extracts text and test/value/unit/reference-range associations, lets a user verify the extracted values, maps supported values into the exact training feature schema, and runs a versioned MLP model to return a research prediction with calibrated probabilities (only if calibration is supported), explanations, data-quality warnings, and clear limitations.

The application also includes a model-development workspace/dashboard that records datasets, preprocessing versions, training runs, validation/test metrics, confusion matrices, calibration results, model artifacts, and deployment versions. Charts are rendered from stored structured records; charts themselves are not the source of truth.

## Non-negotiable design principles

1. **No claim of perfect prediction.** Report measured held-out performance and uncertainty.
2. **Human verification before inference.** PDF-extracted values are editable/confirmable before the model runs.
3. **Schema compatibility.** Never feed arbitrary report values into a model without an explicit mapping to the model's training schema.
4. **No silent imputation at prediction time.** Missing required features trigger a clear incomplete-input state or a separately validated reduced-feature model.
5. **Strict train/validation/test separation.** Do not tune using the final test set.
6. **Reproducibility.** Every run records dataset fingerprint, code/config version, feature schema, random seed, split IDs, and artifact checksum.
7. **Privacy by default.** Health reports are sensitive. Collect the minimum required, encrypt transport/storage, restrict access, set retention rules, and avoid logging report text or direct identifiers.
8. **Research scope.** A historical UCI/KEEL dataset may not represent current clinical populations or a user's lab report. Do not present predictions as medical advice.

## Suggested initial acceptance criteria

- PDF upload supports text PDFs and scanned PDFs, with separate extraction paths.
- Every extracted measurement has value, unit (if present), reference interval (if present), source page, and extraction confidence/evidence.
- User can correct extraction before inference.
- Invalid, ambiguous, unsupported, or out-of-distribution inputs are flagged.
- Model is compared with a majority-class baseline and at least Logistic Regression, Random Forest, Gradient Boosting, and MLP; MLP is the planned deployed model only if validation supports it.
- Primary model-selection metric: macro F1, supported by balanced accuracy and per-class recall/precision; report confusion matrix and uncertainty.
- Final test results are evaluated once after selection.
- All runs and metrics are stored as structured records and can be plotted later.
- Prediction results include model version, timestamp, warnings, and an audit record without unnecessary raw health data.
- UI displays a non-diagnostic disclaimer and escalation message for uncertain/incomplete results.

---

# 2. Main end-to-end architecture

```mermaid
flowchart TB
    subgraph ACTORS["Actors"]
        U["User / reviewer"]
        DS["Data scientist / admin"]
    end

    subgraph UI["Web UI — React/Next.js or Streamlit MVP"]
        UP["Upload PDF"]
        REVIEW["Review extracted measurements"]
        RESULT["Prediction result + uncertainty"]
        DASH["Research / model dashboard"]
        HISTORY["Report & prediction history (authorized users only)"]
    end

    subgraph API["Backend API"]
        GW["API gateway / HTTPS"]
        AUTH["Authentication, authorization, rate limiting"]
        UPLOAD["Upload validation service"]
        JOB["Job queue / status API"]
        REPORT["Report extraction orchestration"]
        MAP["Clinical term normalization + feature mapper"]
        VALID["Input validation + schema / OOD checks"]
        INFER["Inference service"]
        RUNS["Experiment / metric query API"]
        AUDIT["Audit and application event service"]
    end

    subgraph PIPE["Asynchronous PDF pipeline"]
        STORE["Private object storage: encrypted original PDF"]
        AV["File type, size, malware and PDF safety checks"]
        TEXT["Text extraction: PyMuPDF/pdfplumber"]
        OCR["OCR fallback: Tesseract or managed OCR"]
        PARSE["Layout-aware parsing: tables, labels, values, units, ranges"]
        EVIDENCE["Evidence spans + page coordinates + confidence"]
        HUMAN["Human review / correction"]
    end

    subgraph ML["ML inference"]
        SCHEMA["Versioned input schema"]
        PRE["Saved preprocessing pipeline"]
        MODEL["Versioned MLP model"]
        CAL["Optional probability calibration"]
        EXPLAIN["Feature contribution / explanation service"]
        POLICY["Abstention and safety rules"]
    end

    subgraph DATA["Persistence"]
        DB[("PostgreSQL: users, jobs, extracted values, predictions, model metadata, runs, metrics, audit")]
        OBJ[("Private object storage: PDFs, model artifacts, plots/reports")]
        TRACK["Experiment tracker / model registry (MLflow optional)"]
    end

    subgraph TRAIN["Offline training / CI pipeline"]
        RAW["Immutable source dataset + provenance"]
        AUDITDATA["Data audit, schema, duplicates, label and leakage checks"]
        SPLIT["Stratified train/validation/test split"]
        FE["Fit preprocessing on training folds only"]
        TUNE["Cross-validation + hyperparameter search"]
        EVAL["Validation metrics + calibration + error analysis"]
        GATE{"Quality / reproducibility gate"}
        REGISTER["Register candidate model + metadata"]
        DEPLOY["Controlled deployment / rollback"]
    end

    U --> UP
    U --> REVIEW
    U --> RESULT
    DS --> DASH
    DS --> HISTORY
    UP --> GW --> AUTH --> UPLOAD --> AV
    AV -->|Accepted| STORE
    STORE --> JOB
    JOB --> REPORT
    REPORT --> TEXT
    TEXT -->|Text sufficient| PARSE
    TEXT -->|Scanned / poor text| OCR --> PARSE
    PARSE --> EVIDENCE --> DB
    EVIDENCE --> HUMAN
    HUMAN --> MAP
    REVIEW --> HUMAN
    HUMAN --> MAP
    MAP --> VALID --> SCHEMA --> PRE --> MODEL --> CAL --> POLICY
    MODEL --> EXPLAIN
    POLICY --> RESULT
    RESULT --> DB
    UPLOAD --> DB
    JOB --> DB
    GW --> AUDIT
    REPORT --> AUDIT
    INFER -. inference orchestration .-> PRE
    INFER -.-> POLICY
    RUNS --> DB
    DASH --> RUNS
    HISTORY --> DB
    STORE --> OBJ
    RAW --> AUDITDATA --> SPLIT --> FE --> TUNE --> EVAL --> GATE
    GATE -->|Pass| REGISTER --> TRACK --> DEPLOY
    GATE -->|Fail| TUNE
    REGISTER --> OBJ
    DEPLOY --> MODEL
    TRAIN --> DB
    AUDIT --> DB
```

**Diagram notes**
- The original PDF belongs in private object storage, not in public static hosting.
- The model service receives a normalized, schema-validated feature vector—not raw PDF text.
- Human review is a required stage in the initial version.
- Offline training and online inference are separate workflows.
- The database stores structured metrics; dashboard graphs are queried/rendered from those records.
- Use the same versioned preprocessing object during training and inference.

---

# 3. PDF upload → extraction → verified feature vector

```mermaid
flowchart TD
    A["User selects PDF"] --> B["Frontend checks extension and size"]
    B --> C["Backend verifies MIME/signature, size, page count and PDF safety"]
    C -->|Rejected| ERR["Reject safely with actionable message"]
    C -->|Accepted| D["Store encrypted PDF in private object storage"]
    D --> E["Create report job + checksum + status"]
    E --> F["Extract embedded text and page layout"]
    F --> G{"Text quality sufficient?"}
    G -->|Yes| H["Parse text and tables"]
    G -->|No| I["Render pages and OCR"]
    I --> J["OCR text + coordinates + confidence"]
    J --> H
    H --> K["Identify candidate test names, values, units, ranges, flags"]
    K --> L["Normalize synonyms and units where safe"]
    L --> M["Attach evidence: page, snippet/coordinates, parser confidence"]
    M --> N["Validate numeric format, units, duplicates, reference intervals"]
    N --> O["Show review screen with source evidence"]
    O --> P{"User confirms/corrects values?"}
    P -->|No / ambiguous| Q["Request correction or mark unsupported"]
    Q --> O
    P -->|Yes| R["Map to versioned model feature schema"]
    R --> S{"All required fields and constraints satisfied?"}
    S -->|No| T["Incomplete input: no prediction; explain missing/unsupported fields"]
    S -->|Yes| U["Check out-of-distribution / plausibility rules"]
    U --> V{"Safe to score?"}
    V -->|No| W["Abstain / request clinician or manual review"]
    V -->|Yes| X["Run versioned preprocessing + MLP"]
    X --> Y["Store prediction, model version, feature vector hash, warnings"]
    Y --> Z["Display result with calibrated probability if validated"]
```

## PDF extraction requirements

### Stage A — Upload safety
- Allow only supported PDF files; validate file signature rather than trusting extension alone.
- Set maximum upload size and page count.
- Scan or sandbox files where practical; never execute embedded content.
- Use random server-side object names, not user-supplied filenames.
- Do not expose storage URLs publicly; use short-lived signed URLs if needed.
- Add upload throttling, job timeouts, and per-user quotas.

### Stage B — Text extraction and OCR
- First attempt embedded-text extraction.
- If the PDF is scanned, text is empty, or layout quality is poor, render pages and run OCR.
- Keep extraction method and version (for example `pymupdf-vX` or `tesseract-vX`).
- Preserve page number and bounding box/line evidence for each value.
- Do not treat OCR confidence as clinical confidence; it measures text-recognition quality only.

### Stage C — Lab-result parsing
Represent each measurement as a structured object:

```json
{
  "raw_test_name": "TSH",
  "canonical_test_name": "TSH",
  "raw_value": "2.1",
  "numeric_value": 2.1,
  "raw_unit": "mIU/L",
  "canonical_unit": "mIU/L",
  "reference_range": {"low": 0.4, "high": 4.0},
  "flag": "not_marked",
  "source_page": 1,
  "evidence_text": "TSH 2.1 mIU/L (0.4–4.0)",
  "extraction_method": "embedded_text",
  "parser_confidence": 0.97,
  "user_verified": false
}
```

The numbers above are illustrative only, not universal reference ranges. Reference intervals depend on the laboratory, method, patient context, and report. Do not hardcode universal ranges as diagnosis rules.

### Stage D — Normalization and mapping
- Maintain a reviewed dictionary of test-name synonyms, abbreviations, units, and supported conversions.
- Apply unit conversions only where dimensional equivalence and conversion rules are explicitly defined and tested.
- Preserve the raw value and raw unit alongside normalized values.
- If a test cannot be mapped to a training feature, mark it unsupported; do not guess.
- Separate **lab-report parsing** from **model feature mapping**. A successfully extracted TSH value does not imply the model accepts TSH as a standalone feature.
- The UCI/KEEL dataset may include binary/categorical indicators and encoded clinical variables that cannot be derived from a typical lab report. The model may require inputs unavailable in the PDF. Never silently invent them.

### Stage E — Human verification
Show a review table with:
- Test name as written
- Normalized name
- Value and unit
- Lab reference interval and flag
- Source page / highlighted evidence
- Extraction confidence
- Edit/confirm control
- Warnings for duplicates, ambiguity, unit mismatch, or unsupported fields

Only verified, schema-compatible data can proceed to inference in the first release.

---

# 4. Dataset preparation and data-quality phase

```mermaid
flowchart TD
    A["Download KEEL .dat or UCI ANN files"] --> B["Record source URL, retrieval date, license/terms and checksum"]
    B --> C["Parse using dataset-specific loader"]
    C --> D["Validate row count, columns, feature types and target labels"]
    D --> E["Profile class balance and feature distributions"]
    E --> F["Check duplicates and exact/near duplicate overlap"]
    F --> G["Check missing values, sentinels, invalid encodings and ranges"]
    G --> H["Review target leakage and post-diagnosis/treatment indicators"]
    H --> I["Create data dictionary and feature provenance"]
    I --> J{"Official train/test split available and chosen?"}
    J -->|Yes| K["Keep official test locked; split official training into train/validation"]
    J -->|No| L["Create stratified train/validation/test split with fixed seed"]
    K --> M["Fit all transformations only inside training folds"]
    L --> M
    M --> N["Save split IDs, dataset fingerprint and schema version"]
    N --> O["EDA and baseline"]
```

## KEEL `.dat` versus UCI ANN data
Choose one source as the primary experiment. Do not concatenate both versions until you have demonstrated that their records are independent and their schemas/labels match. If using the UCI ANN files, preserve their predefined test set. If using the KEEL file, create a reproducible stratified split and document the random seed.

## Data audit checklist
- Class counts and class proportions
- Feature types and encoded categorical values
- Missing values and dataset-specific missing-value markers
- Duplicates and possible patient/record overlap
- Data leakage, especially features that encode a known diagnosis or treatment
- Feature availability at the intended point of screening
- Target mapping documented from source documentation
- Data fingerprint and source provenance
- Split isolation verified
- Feature distribution plots and correlation review

---

# 5. MLP training and model-selection pipeline

```mermaid
flowchart TD
    A["Versioned training dataset"] --> B["Locked test set separated"]
    B --> C["Training and validation data"]
    C --> D["Stratified cross-validation on training partition"]
    D --> E["Pipeline: imputer/encoder/scaler as appropriate"]
    E --> F["MLPClassifier candidate"]
    F --> G["Tune hidden layers, activation, alpha, learning rate, batch size and early stopping strategy"]
    G --> H["Compare class-weighting/resampling strategies inside folds only"]
    H --> I["Track fold scores, convergence, warnings, time and parameters"]
    I --> J["Compare with majority baseline + Logistic Regression + Random Forest + boosting"]
    J --> K["Select using macro F1 plus balanced accuracy and per-class recall"]
    K --> L["Evaluate candidate on validation set"]
    L --> M["Inspect confusion matrix, class errors, PR/ROC curves and calibration"]
    M --> N{"Quality gate and intended-use review pass?"}
    N -->|No| O["Diagnose errors, leakage, data issues; revise experiment"]
    O --> D
    N -->|Yes| P["Freeze pipeline, feature schema, threshold/abstention policy"]
    P --> Q["One-time final evaluation on locked test set"]
    Q --> R["Persist final report and metrics"]
    R --> S["Register artifact + checksum + metadata"]
    S --> T["Stage deployment and smoke tests"]
    T --> U["Promote version or rollback"]
```

## Recommended modeling strategy

### Baseline and candidate models
1. Majority-class dummy baseline.
2. Logistic Regression with appropriate preprocessing.
3. Random Forest.
4. Gradient Boosting or another suitable tabular boosting implementation.
5. MLP as the intended neural-network candidate.

Do not assume MLP will be the winner. Use it in production only if its held-out metrics, calibration, stability, and error profile justify that choice.

### MLP preprocessing
- Scale numerical inputs using a scaler fitted only on the training fold.
- Encode categorical/binary features consistently with the dataset schema.
- Put learned preprocessing and the estimator into one saved pipeline.
- Fix and record random seeds, but do not interpret one seed as proof of stability.
- Test multiple seeds or repeated stratified cross-validation to assess variation.
- Track convergence warnings and whether training loss stabilizes.
- Tune hidden layer sizes, regularization (`alpha`), learning rate, batch size, activation, and early-stopping configuration.
- Do not apply SMOTE to validation/test sets. If used, apply only within training folds and compare to class weighting.
- Do not use test results to select features, thresholds, or hyperparameters.

### Candidate training record
Record:
- run ID, timestamp, user/service identity
- dataset fingerprint and source
- train/validation/test split identifiers
- feature schema version and target mapping
- preprocessing pipeline version
- model type and all hyperparameters
- code commit / Git SHA and package versions
- random seed(s), CV folds and fold membership
- training duration, convergence status, warnings
- fold-level and aggregate metrics
- artifact URI and checksum
- selection rationale and reviewer
- status: queued, running, completed, failed, rejected, promoted

---

# 6. Evaluation metrics and quality gates

## Primary reporting
- **Macro F1-score:** primary model-selection metric so each class contributes equally.
- **Balanced accuracy:** mean recall across classes.
- **Per-class recall/sensitivity:** essential for understanding missed cases.
- **Per-class precision:** shows how many predicted cases of a class are correct.
- **Confusion matrix:** identifies which classes are confused.
- **Overall accuracy:** report, but never use alone.
- **Macro and weighted F1:** report both, clearly distinguishing them.
- **One-vs-rest ROC-AUC and precision-recall curves:** only where class scores and evaluation are appropriate; PR analysis is particularly informative for rare classes.
- **Log loss and calibration plot/Brier score:** for probability quality where correctly implemented.
- **Confidence intervals:** use an appropriate bootstrap or repeated evaluation method when feasible.
- **Inference latency, throughput, memory use:** operational metrics for deployment.
- **Extraction quality:** field-level exact/numeric match rate, unit mapping accuracy, unsupported-field rate, and human-correction rate, measured on a manually annotated PDF test set.

## Do not invent targets or claim success in advance
Set target thresholds before final evaluation, justify them for the educational screening purpose, and report actual results. If a metric misses its target, report the gap. Clinical sensitivity thresholds cannot be chosen responsibly from the dataset alone without intended-use and clinical input.

## Validation versus final test
- Cross-validation: development and hyperparameter selection.
- Validation set: model comparison, calibration, and abstention policy selection.
- Locked test set: final report after all choices are frozen.
- If any test result influences a change, that set is no longer an untouched test set; obtain a new independent test set for a truly final evaluation.

## Error analysis
- Review false negatives and false positives per class.
- Check performance across available demographic/feature subgroups when data support it, while avoiding unsupported fairness claims.
- Compare predictions with the true label, not only overall score.
- Check calibration and distribution shift.
- Document limitations due to historic data, sample selection, labels, and features.

---

# 7. Application UI flow and professional UX

```mermaid
flowchart LR
    A["Landing / Sign in"] --> B["Dashboard"]
    B --> C["Upload report"]
    C --> D["Processing status"]
    D --> E["Extraction review"]
    E -->|Fix values| E
    E -->|Confirm| F["Input compatibility check"]
    F -->|Incomplete / unsupported| G["Missing fields explanation"]
    F -->|Valid| H["Screening result"]
    H --> I["Prediction explanation and uncertainty"]
    H --> J["Export/share report with consent"]
    B --> K["History"]
    B --> L["Model performance"]
    B --> M["Methodology / privacy / limitations"]
    K --> N["Open prior result"]
```

## Recommended screens

### A. Landing and authentication
- Clear purpose: research screening prototype.
- Sign-in and privacy notice.
- No patient data in URL query strings or browser analytics.
- Avoid implying clinical approval/certification.

### B. Main dashboard
- “New report analysis” primary action.
- Recent reports and processing states.
- Model version and last validated release.
- Summary of system status and data-retention policy.
- Separate user-facing screening from researcher-only model dashboards.

### C. PDF upload
- Drag-and-drop plus file picker.
- Supported format, size/page limit, privacy and retention explanation.
- Upload progress, extraction progress and retry.
- Accessible errors with a clear recovery action.

### D. Extraction review
- Left: PDF page preview.
- Right: extracted measurement cards/table.
- Highlight source text or bounding boxes.
- Edit value/unit/reference range and confirm each measurement.
- Display OCR/parser confidence separately from clinical interpretation.
- Warn when a measurement is ambiguous or appears more than once.

### E. Result page
- Neutral “model output” label, not “diagnosis.”
- Predicted dataset class and probability estimates only if calibration is justified.
- Clear uncertainty and missing-data warnings.
- Explanation of influential model features, with caveat that explanation is not causation.
- Data and model version, timestamp, and scope disclaimer.
- If low confidence, OOD, missing required features or extraction uncertainty crosses policy thresholds: abstain and explain why.

### F. Researcher model dashboard
- Runs list with status, version, dataset fingerprint, and run comparison.
- Model comparison table.
- Training vs validation learning curves where recorded.
- CV fold score distribution.
- Confusion matrix and per-class metrics.
- ROC/PR curves and calibration charts.
- Feature importance/SHAP summaries.
- Data quality and extraction QA panels.
- Deployment history and rollback controls.

### G. History and export
- Access-controlled report history.
- Delete/export options according to retention policy.
- Export includes the model output, not an asserted medical diagnosis.
- Avoid storing generated exports indefinitely by default.

## UI design guidance
- Use a clean design system with typography scale, spacing tokens, clear hierarchy, keyboard accessibility, and responsive layout.
- Use restrained clinical-neutral colors; never use red/green alone to indicate medical status.
- Provide skeleton/loading states, empty states, retry states, and meaningful error messages.
- Separate patient-facing screens from admin/research screens using role-based access.
- Charts must include titles, axis labels, legends, class order, sample counts, and model/run versions.

---

# 8. Backend services and API contracts

For a first release, use a modular monolith rather than many microservices. Split out worker/inference processes only when needed.

## Suggested modules
- `auth`: sessions, roles, authorization
- `uploads`: validation and private object storage
- `jobs`: asynchronous job lifecycle
- `pdf_extraction`: embedded text and OCR adapters
- `lab_parser`: table/layout parsing and term normalization
- `feature_mapping`: versioned mapping into model schema
- `inference`: artifact loading, preprocessing, prediction, abstention
- `explanations`: feature attribution and result narrative templates
- `experiments`: training run metadata and metric records
- `model_registry`: candidate/staged/production artifacts
- `dashboard`: authorized metric queries and chart data
- `audit`: security and lifecycle events
- `retention`: scheduled deletion and expiry policies

## Suggested endpoints

| Method + endpoint | Purpose |
|---|---|
| `POST /api/v1/reports` | Upload PDF; returns report ID and job ID |
| `GET /api/v1/jobs/{job_id}` | Poll extraction job status |
| `GET /api/v1/reports/{report_id}/extractions` | Retrieve extracted fields and evidence |
| `PATCH /api/v1/reports/{report_id}/extractions` | Correct/confirm extracted fields |
| `POST /api/v1/reports/{report_id}/screenings` | Validate verified feature vector and create prediction |
| `GET /api/v1/screenings/{screening_id}` | Read result, warnings, model version |
| `GET /api/v1/screenings/{screening_id}/explanation` | Read explanation and its limitations |
| `GET /api/v1/experiments` | List authorized training runs |
| `GET /api/v1/experiments/{run_id}` | Read configuration, metrics and status |
| `GET /api/v1/experiments/{run_id}/metrics` | Retrieve structured metrics/learning curves |
| `GET /api/v1/models` | List model versions and states |
| `POST /api/v1/models/{model_id}/promote` | Admin-only controlled promotion |
| `POST /api/v1/models/{model_id}/rollback` | Admin-only rollback |
| `GET /api/v1/dashboard/summary` | Aggregated metrics and operational health |

### API rules
- Validate every request with a schema.
- Use authentication and per-resource authorization.
- Add rate limits, upload limits, timeouts, pagination, idempotency where appropriate, and consistent error codes.
- Never accept arbitrary filesystem paths or model artifact paths from users.
- Never expose raw storage credentials or unrestricted object URLs.
- Use structured logs with correlation IDs, but do not log raw PDF text, tokens, or sensitive health values.
- Version API, feature schema, preprocessing pipeline, and model separately.

---

# 9. Database and object-storage design

Use **PostgreSQL** for structured application and experiment data. Use private object storage for original PDFs and larger binary artifacts. Use MLflow or equivalent as an optional experiment tracker/model registry; do not rely on the UI chart as the only record.

```mermaid
erDiagram
    USERS ||--o{ REPORTS : uploads
    REPORTS ||--o{ EXTRACTION_JOBS : processed_by
    REPORTS ||--o{ EXTRACTED_MEASUREMENTS : contains
    REPORTS ||--o{ SCREENINGS : produces
    USERS ||--o{ SCREENINGS : requests
    MODEL_VERSIONS ||--o{ SCREENINGS : serves
    MODEL_VERSIONS ||--o{ TRAINING_RUNS : candidate_for
    DATASET_VERSIONS ||--o{ TRAINING_RUNS : uses
    TRAINING_RUNS ||--o{ RUN_METRICS : records
    TRAINING_RUNS ||--o{ CV_FOLD_RESULTS : records
    TRAINING_RUNS ||--o{ ARTIFACTS : produces
    TRAINING_RUNS ||--o{ AUDIT_EVENTS : audited_by
    USERS ||--o{ AUDIT_EVENTS : initiates

    USERS {
        uuid id PK
        string role
        string auth_subject
        datetime created_at
        datetime disabled_at
    }
    REPORTS {
        uuid id PK
        uuid user_id FK
        string object_key
        string file_sha256
        string status
        datetime uploaded_at
        datetime delete_after
    }
    EXTRACTION_JOBS {
        uuid id PK
        uuid report_id FK
        string status
        string extractor_version
        string error_code
        datetime started_at
        datetime completed_at
    }
    EXTRACTED_MEASUREMENTS {
        uuid id PK
        uuid report_id FK
        string raw_name
        string canonical_name
        string raw_value
        float numeric_value
        string raw_unit
        string canonical_unit
        string reference_range
        int source_page
        string evidence_ref
        float parser_confidence
        boolean user_verified
    }
    SCREENINGS {
        uuid id PK
        uuid report_id FK
        uuid user_id FK
        string model_version
        string feature_schema_version
        string predicted_class
        string probabilities_json
        string warnings_json
        string explanation_ref
        string status
        datetime created_at
    }
    DATASET_VERSIONS {
        uuid id PK
        string name
        string source_url
        string fingerprint
        string schema_version
        string target_mapping
        datetime imported_at
    }
    TRAINING_RUNS {
        uuid id PK
        uuid dataset_id FK
        uuid model_version_id FK
        string git_sha
        string config_json
        string split_manifest_ref
        string status
        float duration_seconds
        datetime started_at
        datetime completed_at
    }
    RUN_METRICS {
        uuid id PK
        uuid run_id FK
        string split_name
        string metric_name
        string class_label
        float metric_value
        int step
        datetime recorded_at
    }
    CV_FOLD_RESULTS {
        uuid id PK
        uuid run_id FK
        int fold_number
        string metric_name
        string class_label
        float metric_value
    }
    MODEL_VERSIONS {
        uuid id PK
        string model_name
        string artifact_uri
        string artifact_sha256
        string preprocessing_version
        string feature_schema_version
        string status
        datetime created_at
        datetime promoted_at
    }
    ARTIFACTS {
        uuid id PK
        uuid run_id FK
        string artifact_type
        string object_key
        string checksum
        string metadata_json
    }
    AUDIT_EVENTS {
        uuid id PK
        uuid user_id FK
        uuid run_id FK
        string event_type
        string resource_type
        string resource_id
        string outcome
        datetime created_at
    }
```

## Database design notes
- Add foreign keys, indexes, migrations, retention jobs, and role-based access.
- Use JSONB for flexible metric metadata only where appropriate; keep query-critical metrics normalized.
- Store one metric row per run/split/metric/class/step so graphs can be reconstructed.
- Save confusion matrices and curve coordinates as structured artifacts or normalized point records with run/version metadata.
- Store raw PDF and bulky plots in object storage, not as database blobs.
- Store only the minimum required patient/report data. If report contents are not needed after processing, delete them according to policy.
- Avoid raw patient identifiers in experiment dashboards.
- Encrypt data in transit and at rest; manage secrets outside source code.
- Restrict access to research metrics separately from patient reports.

---

# 10. Metric and chart persistence

```mermaid
flowchart LR
    A["Training callback / evaluator"] --> B["Metric event schema"]
    B --> C["Validate name, split, class, step and value"]
    C --> D["Persist to PostgreSQL"]
    B --> E["Persist plots / confusion matrix / curves as artifacts"]
    D --> F["Dashboard query API"]
    E --> F
    F --> G["Frontend chart components"]
    G --> H["Filter by run, model, split, class and version"]
```

## Store these chart-ready data

| Chart | Data to persist |
|---|---|
| Training curve | epoch/iteration, training loss, validation loss, run ID |
| CV comparison | fold number, metric name/value, model config |
| Model leaderboard | model/run ID, macro F1, balanced accuracy, per-class recall, runtime |
| Confusion matrix | true class, predicted class, count, split, run ID |
| ROC/PR curves | curve type, class, threshold, FPR/TPR or precision/recall, run ID |
| Calibration | probability bin, mean predicted probability, observed frequency, class/run |
| Feature importance | feature name, importance method/value, model version |
| SHAP summary | feature name, attribution summary and artifact reference |
| PDF extraction QA | field type, extraction method, exact-match/numeric-match outcome, correction rate |
| Production health | request latency, error rate, abstention rate, model version |
| Data quality | null counts, invalid values, duplicate count, class distribution by dataset version |

**Graph data should remain traceable to a run ID and model version.** Never overwrite historical metrics when a new model is trained. Mark runs as candidate, rejected, promoted, or superseded rather than deleting their history.

---

# 11. MLOps, artifact versioning and deployment

```mermaid
flowchart TD
    A["Commit code + config"] --> B["CI: lint, unit tests, schema tests"]
    B --> C["Dataset checks and leakage checks"]
    C --> D["Train + cross-validation"]
    D --> E["Evaluation report and artifacts"]
    E --> F{"Approval gates pass?"}
    F -->|No| G["Keep candidate rejected; record reason"]
    F -->|Yes| H["Register immutable artifact"]
    H --> I["Integration test with fixed sample fixtures"]
    I --> J["Staging deployment"]
    J --> K["Smoke, latency, security and output-schema tests"]
    K --> L{"Deployment approved?"}
    L -->|No| M["Keep previous production version"]
    L -->|Yes| N["Promote version and record approver"]
    N --> O["Monitor errors, drift, latency and abstention"]
    O --> P{"Regression / incident?"}
    P -->|Yes| Q["Rollback to known-good version"]
    P -->|No| O
```

## Artifact bundle
Package and checksum:
- trained MLP and preprocessing pipeline
- exact input feature order, names, dtypes, category mappings
- label encoder / target mapping
- feature schema version
- probability calibration artifact, if used
- abstention policy and thresholds, if used
- training config, seed and split manifest
- dataset fingerprint and provenance
- metrics and evaluation report
- package/runtime versions
- code commit hash
- artifact creation timestamp

Load only trusted, integrity-checked model artifacts. Avoid loading arbitrary user-provided serialized models.

---

# 12. Security, privacy and clinical safety

## Privacy/security controls
- HTTPS/TLS everywhere.
- Authentication, role-based authorization and per-report ownership checks.
- Private object storage, encryption at rest, expiring signed URLs.
- Secrets in environment/secret manager, never committed to Git.
- Upload validation, request rate limiting and safe OCR/PDF processing.
- Audit report access, extraction edits, predictions, model promotion, and deletion.
- Minimize health data in logs; redact identifiers and never log credentials.
- Define retention, user deletion, backup expiry and incident-response procedures.
- Restrict admin dashboards and model-promotion endpoints.
- Use CSRF protection where applicable and secure cookies/session configuration.
- Keep dependencies patched and scan dependencies/artifacts.
- Obtain consent and explain processing before accepting real reports.

## Clinical-safety controls
- Label outputs as model estimates, not a diagnosis.
- Show data/model limitations and the model's tested population.
- No prediction if required features are absent or schema mapping is uncertain.
- Abstain on unsupported report formats, poor extraction, invalid units, or out-of-distribution inputs.
- Do not convert a dataset class into a treatment recommendation.
- Do not suggest medication, dosage, or changes to prescribed care.
- Explain that lab reference ranges and interpretation depend on clinical context.
- Seek appropriate clinician and ethics/privacy review before any real-world patient use.
- Do not use the application to make clinical decisions until appropriately validated for that intended use.

---

# 13. Observability and monitoring

Monitor four distinct areas:

1. **Application:** request count, p50/p95 latency, API errors, job queue delay, worker failures.
2. **PDF pipeline:** OCR fallback rate, extraction time, parser failure rate, human correction rate, field-level extraction accuracy on a labeled QA set.
3. **Model serving:** inference latency, invalid-input rate, abstention rate, prediction distribution, model version, resource usage.
4. **Data/model quality:** input distribution drift, missingness drift, calibration when labels later become available, and performance on an appropriately labeled independent evaluation set.

Do not label changing prediction proportions as “accuracy drift” without ground-truth labels. Avoid collecting raw medical values in general observability tools.

---

# 14. Recommended repository structure

```text
thyroscreen/
├── frontend/                     # React/Next.js UI, or replace with Streamlit MVP
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   ├── charts/
│   │   └── api/
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   ├── auth/
│   │   ├── uploads/
│   │   ├── jobs/
│   │   ├── extraction/
│   │   ├── parsing/
│   │   ├── feature_mapping/
│   │   ├── inference/
│   │   ├── experiments/
│   │   ├── model_registry/
│   │   ├── dashboards/
│   │   ├── audit/
│   │   └── db/
│   ├── migrations/
│   └── tests/
├── ml/
│   ├── notebooks/
│   ├── data_audit/
│   ├── pipelines/
│   ├── configs/
│   ├── train.py
│   ├── evaluate.py
│   ├── validate_data.py
│   └── reports/
├── workers/
│   ├── pdf_worker.py
│   └── training_worker.py
├── artifacts/                    # local dev only; production artifacts in object storage
├── tests/
│   ├── fixtures/
│   ├── test_pdf_extraction.py
│   ├── test_feature_mapping.py
│   ├── test_no_data_leakage.py
│   ├── test_model_schema.py
│   └── test_authorization.py
├── infra/
│   ├── docker/
│   └── deployment/
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── model_card.md
│   ├── privacy_retention.md
│   └── api_contracts.md
├── .env.example
├── requirements.txt
└── README.md
```

For a fast student MVP, simplify to Python + Streamlit + scikit-learn + PostgreSQL + private object storage. You can later split frontend/backend and workers. Keep logical modules separate even if they initially run in one process.

---

# 15. Implementation phases and gates

| Phase | Build | Exit gate |
|---|---|---|
| 0. Scope and data provenance | Confirm KEEL/UCI version, target labels, permitted use, intended user and disclaimers | Feature/label data dictionary approved |
| 1. Dataset audit | Parse data, verify schema, class balance, duplicates, missingness and leakage | Reproducible data audit passes |
| 2. EDA and baseline | EDA notebook, majority baseline, first stratified evaluation | Baseline report committed |
| 3. MLP experiments | Pipeline, stratified CV, tuning, baseline comparisons, repeated seeds | Candidate selected from validation only |
| 4. Evaluation | Locked test evaluation, class-wise metrics, calibration, error analysis | Evaluation report frozen |
| 5. PDF extraction | Text extraction, OCR fallback, table parsing, evidence and QA fixtures | Field-level extraction quality measured |
| 6. Feature mapping/review | Synonym/unit dictionary, schema validation, editable review UI | No unverified or incompatible input reaches model |
| 7. Backend and database | Auth, upload/job APIs, schema migrations, prediction persistence | Authorization and data-integrity tests pass |
| 8. Rich UI and dashboards | Upload/review/results/history, training charts, comparison dashboard | Charts match persisted metric records |
| 9. Deployment | Staging, secrets, private storage, migrations, monitoring, rollback | Smoke/security/rollback tests pass |
| 10. Documentation | README, architecture, model card, limitations, demo script | Another developer can reproduce the pipeline |

---

# 16. Key tests that should not be skipped

- Dataset row/column/label counts match the documented source.
- Train/validation/test records do not overlap.
- Preprocessing is fitted within the training folds only.
- Target and post-diagnosis leakage checks are documented.
- Model input feature names/order exactly match the saved schema.
- Unknown categories, invalid units, missing features, NaN and infinite values are handled safely.
- A PDF parser test suite covers text PDFs, scans, multi-column reports, tables, duplicates, and ambiguous values.
- OCR/parser output is checked against a manually annotated test set.
- Corrected user values persist and are the values actually sent to inference.
- No prediction is produced for incompatible or unverified input.
- Probability output sums to approximately one when applicable; calibration is evaluated separately.
- Historical metrics cannot be silently overwritten.
- Dashboard queries are scoped to authorized users.
- User A cannot read User B's reports or predictions.
- PDF storage is private and deletion/retention behavior is tested.
- Model promotion is authorized and rollback works.
- Logs do not contain raw PDF text, credentials, or unnecessary personal data.

---

# 17. Final recommended scope

**Build first:** KEEL dataset audit → MLP and baseline comparison → reproducible evaluation → Streamlit upload/review/prediction interface → PostgreSQL metrics and prediction records → charts generated from stored metrics.

**Build next:** OCR fallback, richer PDF layout parsing, extraction QA set, authentication, private object storage, experiment tracking, model registry, monitoring and deployment automation.

**Do not build yet:** automatic diagnosis, treatment suggestions, fully autonomous clinical decisions, or an elaborate microservice architecture. They add risk and complexity without proving the core system works.

The most important architectural decision is the boundary between PDF extraction and prediction: the parser produces candidate observations with evidence; the user verifies them; a strict mapper checks whether the verified data matches the exact model schema; only then can the versioned model run. That separation is essential for reliability and auditability.
