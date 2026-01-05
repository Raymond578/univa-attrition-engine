# UNiVA — Config‑Driven Multi‑Domain Tabular ML Engine  
Classification + Regression + Fairness Audit + GenAI Auto‑Docs (Capstone)

UNiVA is a **YAML‑configured** machine learning system designed for **tabular datasets** across different domains. With the same codebase, you can run:

- **Classification** (binary or multiclass): *“Who is at risk?”*  
- **Regression**: *“How severe / how urgent?”* (continuous outcomes)

It emphasizes **software engineering best practices** for reproducible ML runs:
- Config‑driven behavior (no code changes per dataset)
- Structured artifacts per run (`models/`, `reports/`, `logs/`)
- Data‑quality gates with **graceful exit + remediation guidance**
- Ethical AI via **fairness/bias auditing**
- Optional **GenAI** outputs (EDA summary, data dictionary, model interpretation)

---

## Project Title
**UNiVA (Universal Multi‑Domain Tabular ML Engine)**

## Project Description
UNiVA executes end‑to‑end ML experiments (Phase 1–6) using a YAML config:
1. Load dataset + validate contract (data quality)
2. Build preprocessing + train candidate models
3. Evaluate and select best model by primary metric
4. Save artifacts + generate reports/plots
5. Run fairness audit (group‑sliced metrics)
6. Generate GenAI documentation bundle (optional)

## Executive summary
UNiVA is a configuration-driven (YAML) machine learning engine designed to run end-to-end experiments 
on tabular datasets across multiple domains. It supports both classification and regression tasks, automatically 
executes a standardized workflow (data-quality gating, preprocessing, modeling, evaluation, artifact generation, 
fairness auditing, and GenAI narrative outputs), and produces reproducible evidence for technical and business stakeholders.

For this capstone, UNiVA is demonstrated on the university attrition dataset to answer two complementary questions:
- Classification: Who is likely to Drop out / Remain Enrolled / Graduate?
- Regression (severity proxy): How severe is the risk/impact based on a continuous target derived from the same domain?

Final verified runs:
- Classification run_id: 20260105_010323_student_dropout_classification
	- **best model:** log_reg
- Regression run_id: 20260105_014603_student_dropout_regression
	- **best model:** lin_reg


---

## Problem Statement (Capstone framing)
Universities and organizations often have structured historical records (tabular data) but struggle to:
- identify *which* cases are high risk (classification), and
- estimate *how severe* outcomes might be (regression),

while also ensuring **reproducibility, governance, and ethical review**.  
UNiVA addresses this by providing a reusable, config‑driven engine applicable to many domains (education attrition, HR churn, credit risk, health risk scoring, etc.).

---

## Dataset Source and Description
UNiVA supports any tabular CSV dataset where:
- a target column exists (classification/regression), and
- input columns can be declared in YAML under `features`.

### Capstone dataset used
**Predict students’ dropout and academic success** (UCI Machine Learning Repository):  
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

### Related publication / citation
M.V. Martins, D. Tolledo, J. Machado, L.M.T. Baptista, V. Realinho. (2021).  
“Early prediction of student’s performance in higher education: a case study.”  
*Trends and Applications in Information Systems and Technologies*, vol. 1, Advances in Intelligent Systems and Computing. Springer.  
DOI: 10.1007/978-3-030-72657-7_16

UNiVA uses this dataset to demonstrate:
- **Classification**: predict student outcome category (e.g., Dropout/Enrolled/Graduate)
- **Regression**: estimate a continuous “severity/urgency” proxy (e.g., grade/credits-related target)


---

## Repository Structure
A typical project structure:

```
univa-attrition-engine/
├─ configs/                     # YAML configs (one per domain/use-case)
├─ data/
│  ├─ raw/                      # input CSV datasets
│  └─ processed/                # (optional future) cached processed data
├─ docs/                        # project documentation (incl. schema docs)
├─ notebooks/                   # analysis notebooks aligned to engine (templates)
├─ scripts/
│  ├─ run_experiment.py         # MAIN entrypoint (core engine driver)
│  └─ predict.py                # OPTIONAL inference utility (standard predictions.csv)
├─ src/                         # core engine modules
├─ models/                      # saved model bundles per run
├─ reports/                     # plots, leaderboards, fairness, genai docs per run
└─ logs/                        # run logs per run
```

---

## Installation Instructions

### 1) Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Mac/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
If you already have a `requirements.txt`:
```bash
pip install -r requirements.txt
```

If not, generate it from your environment:
```bash
pip freeze > requirements.txt
```

### 3) (Optional) Enable GenAI outputs
Set an environment variable or use a `.env` file if your project supports it:
- `OPENAI_API_KEY=...`

If the key is missing, UNiVA should **skip GenAI gracefully** (or run in dry run mode using config).

---

## How to Run the Code (Core Engine)

### Run an experiment
```bash
python -m scripts.run_experiment --config configs/<your_config>.yaml
```

This produces an experiment bundle under:
- `models/<domain>/<run_id>/`
- `reports/<domain>/<run_id>/`
- `logs/<domain>/<run_id>.log`

> `domain` is derived from the config filename (stem).

---

## Outputs per Run

### Models folder (`models/<domain>/<run_id>/`)
- `model.joblib` — trained pipeline
- `metrics.json` — best model metrics
- `config_snapshot.yaml` — frozen config used for the run
- `data_fingerprint.json` — dataset fingerprint metadata
- `run_manifest.json` — optional MLOps traceability manifest (if included)

### Reports folder (`reports/<domain>/<run_id>/`)
- `leaderboard.csv` — model comparisons
- diagnostic plots (confusion matrix / residuals / correlations, etc.)
- `fairness/` — fairness artifacts (if enabled)
- `genai/` — GenAI docs bundle (if enabled)
- optional `predictions.csv` (if you used `scripts.predict` and auto-output path)

---

## Configuration (YAML) Quick Guide
UNiVA is driven by YAML. A config typically contains:

- `paths.raw_data` — CSV path
- `task.type` — `classification` or `regression`
- `prediction.target_column` — target column name
- `features.*` — feature lists (numeric/categorical/binary/derived/ignore/id_columns)
- `split.*` — train/test split configuration
- `modeling.models_to_train` — candidate models
- `metrics.primary` + metric list
- `reporting.*` — plot toggles
- `fairness.*` — sensitive feature columns + audit controls
- `genai.*` — GenAI controls (enable/dry_run/model/prompting)

### Metric naming consistency
Use metric keys expected by the engine (example: `macro_f1` for macro F1 in classification configs).

---

## Results Summary (What to report)
For each run, include:
- Best model name and primary metric
- Leaderboard top candidates
- Key plots (confusion matrix or residual plots)
- Fairness summary + subgroup performance (if enabled)
- GenAI summaries (if enabled)

Your run bundles (classification + regression) are ideal “capstone evidence packages” to base inferences or evaluation of the dataset.


### Final Demo Run Results (from saved artifacts)

#### Classification — Student Dropout (Multiclass)
**Run ID:** `20260105_010323_student_dropout_classification`  
**Best model:** `log_reg` (ranked by **macro F1**)

| Metric | Value |
| --- | ---:|
| Accuracy | 0.7638 |
| Macro Precision | 0.7047 |
| Macro Recall | 0.6784 |
| Macro F1 | 0.6862 |
| Weighted F1 | 0.7523 |

**Top-3 model comparison (macro F1):**

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---:| ---:| ---:| ---:| ---:|
| log_reg | 0.7638 | 0.7047 | 0.6784 | 0.6862 | 0.7523 |
| grad_boost | 0.7525 | 0.6895 | 0.6641 | 0.6711 | 0.7401 |
| random_forest | 0.7435 | 0.6728 | 0.6325 | 0.6331 | 0.7165 |

#### Regression — Student Dropout “Severity” Proxy
**Run ID:** `20260105_014603_student_dropout_regression`  
**Best model:** `lin_reg` (ranked by **RMSE**, lower is better)

| Metric | Value |
| --- | ---:|
| RMSE | 2.2299 |
| MAE | 1.5087 |
| R² | 0.8163 |

**Top model comparison (RMSE):**

| Model | RMSE | MAE | R² |
| --- | ---:| ---:| ---:|
| lin_reg | 2.2299 | 1.5087 | 0.8163 |
| ridge | 2.2299 | 1.5082 | 0.8163 |
| random_forest | 2.2848 | 1.2894 | 0.8072 |
| grad_boost | 2.3088 | 1.3690 | 0.8031 |

#### Executive-ready interpretation (plain language)
Using the same dataset, UNiVA demonstrates two complementary outputs:

- **Classification (Who is at risk?)** predicts outcome category (**Dropout / Enrolled / Graduate**) so teams can identify which students need attention.
- **Regression (How severe is the risk?)** outputs a continuous **severity proxy** score to prioritize intervention (urgent support vs. monitoring).

Together: **detect risk → prioritize urgency → intervene**.

> Values are taken from `models/<domain>/<run_id>/metrics.json` and model leaderboards under `reports/<domain>/<run_id>/leaderboard.csv`.


## Optional: Standardized Batch Scoring Output (`predictions.csv`)
UNiVA includes an optional inference utility: `scripts/predict.py`.  
This is **outside** the core training engine and **does not affect** training/evaluation/fairness/GenAI.

### Generate predictions
```bash
python -m scripts.predict --config configs/<your_config>.yaml --model models/<domain>/<run_id>/model.joblib --input data/raw/<input>.csv --validate
```

### Include class probabilities (classification)
```bash
python -m scripts.predict --config configs/<config>.yaml --model models/<domain>/<run_id>/model.joblib --input data/raw/<input>.csv --include-proba --validate
```

### Output schema (standardized)
`predictions.csv` always contains:
- `row_id`, `y_pred`
- traceability: `domain`, `run_id`, `model_name`, `task_type`, `scored_at`

Optional:
- `proba_<class>` columns (classification, if enabled)
- `y_true` + `error` (regression) / `correct` (classification) if `--include-truth`

See: `docs/predictions_schema.md`

---

## MLOps: Implemented vs Future Work

### Implemented (MLOps foundations)
- Config snapshotting per run (`config_snapshot.yaml`)
- Data fingerprinting (`data_fingerprint.json`)
- Structured artifact storage by `domain/run_id`
- Logs per run
- Optional `predictions.csv` standardized inference output (batch scoring)
- Optional `run_manifest.json` run traceability (if included)

### Future enhancement
- MLflow/W&B experiment tracking behind a YAML flag
- CI (lint/tests) + pre-commit
- Containerization (Docker)
- API deployment (FastAPI/Flask) + monitoring

---

## Notebooks (How they relate to the engine)
Notebooks are the **human‑facing layer** (EDA/explanation). To stay consistent, they:
- load YAML via `src.config_loader.load_config`
- run the official CLI where needed
- read official artifacts from `reports/` and `models/`

Notebooks are utilized in laying the groundwork for the development of a working system.

---
## AI Assistance Disclosure (Academic Integrity)
AI tools (chatGPT) were used as a support aid for ideation, project planning, scope refinement,
documentation draftingfrom the author'siputs, crash course learning guidance, and troubleshooting.
The author independently reviewed, edited, tested, and verifiedall AI-assisted materials and 
takes full responsibility for the final submission.

---
## Troubleshooting
- Missing columns: run Phase 1 and read `reports/<domain>/<run_id>/data_quality.md` for remediation.
- GenAI enabled but no key: GenAI should skip gracefully (or run in dry mode depending on config).
- Fairness issues: ensure `fairness.sensitive_features` exist in the dataset (post normalization).

---

## Author
**Author:** Raymond Gil Ibarra  
**Program:** Postgraduate Diploma in Artificial Intelligence & Machine Learning (Capstone)  
**Location:** Philippines

---

## License
License: Academic Use Only (non-commerical). See LICENSE.