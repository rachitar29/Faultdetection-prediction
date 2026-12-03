# AI-Based Fault Detection and Predictive Maintenance

An intelligent machine health monitoring system that uses Machine Learning to detect equipment failures, identify abnormal sensor behavior, estimate Remaining Useful Life (RUL), and support predictive maintenance decisions.

## Project Overview

The project aims to analyze industrial sensor data and identify potential equipment failures before they occur.

It combines supervised learning, unsupervised anomaly detection, predictive maintenance analysis, and explainable AI to provide insights into machine health.

The system is designed to support multiple datasets rather than relying on a single fixed dataset schema.

## Key Features

- **Machine Failure Prediction:** Predicts potential equipment failures using trained classification models.
- **Anomaly Detection:** Identifies unusual sensor patterns using unsupervised learning.
- **Predictive Maintenance:** Provides machine health and maintenance-related insights.
- **Remaining Useful Life (RUL):** Estimates the remaining operational life of equipment using NASA C-MAPSS data.
- **Multi-Dataset Support:** Supports dataset inspection, column mapping, schema compatibility checks, and sensor validation.
- **Data Validation:** Detects missing values, invalid readings, duplicate columns, and incompatible sensor data.
- **Model Comparison:** Supports evaluation and comparison of different machine learning algorithms.
- **Explainable AI:** Provides feature-importance and prediction-explanation capabilities.
- **Batch Prediction:** Processes uploaded sensor datasets and generates prediction reports.
- **Historical Analysis:** Supports analysis of previously generated prediction results.

## Machine Learning Models

### Supervised Learning

- Random Forest
- XGBoost
- HistGradientBoosting for RUL prediction

### Unsupervised Anomaly Detection

- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class SVM

Models are trained and evaluated using appropriate dataset-specific workflows. Registered models and their metadata are maintained separately.

## Datasets

### 1. AI4I 2020 Predictive Maintenance Dataset

Used for machine failure classification and anomaly analysis.

Important sensor features:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

### 2. NASA C-MAPSS Dataset

Used for Remaining Useful Life prediction and degradation analysis.

The project includes an FD001-based RUL prediction workflow.

### 3. External Industrial Datasets

The ingestion architecture supports inspection and validation of additional industrial datasets.

External datasets must be checked for schema compatibility, data quality, and target-label reliability before being used for model evaluation or training.

**Important:** Synthetic or manually generated failure labels must not be treated as verified real-world ground truth.

## Project Structure

```text
faultdetection&prediction/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── ml/
│   │   │   ├── datasets/
│   │   │   ├── ingestion/
│   │   │   └── maintenance/
│   │   ├── config.py
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   ├── ml_artifacts/
│   │   ├── model_registry/
│   │   └── reports/
│   │
│   ├── ml_data/
│   │   ├── raw/
│   │   └── external_datasets/
│   │
│   ├── models/
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above highlights the main project directories; individual files and subdirectories may vary.*

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Storage | Joblib |
| Backend | Python API |
| Data Visualization | Dashboard and visualization libraries |
| Explainable AI | SHAP and feature importance |
| Development Tools | VS Code, Git |

## Backend Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd faultdetection&prediction
```

### 2. Create a virtual environment

On Windows PowerShell:

```powershell
cd backend
python -m venv venv
```

### 3. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

If using the root requirements file:

```powershell
pip install -r ..\requirements.txt
```

Alternatively, install from the backend requirements file if that is the dependency file maintained for your backend:

```powershell
pip install -r requirements.txt
```

### 5. Run the backend

From the `backend` directory:

```powershell
python -m uvicorn app.main:app --reload
```

Check the application documentation at:

```text
http://127.0.0.1:8000/docs
```

## Running Tests

Run the backend tests from the backend directory:

```powershell
python -m pytest tests -v
```

## Model and Data Management

- Registered models are stored separately from raw datasets.
- Model metadata is maintained alongside registered model artifacts.
- Dataset-specific validation and compatibility checks help prevent incompatible input from reaching a model.
- Batch prediction reports are generated separately from model artifacts.
- Existing trained models should not be overwritten by dataset ingestion or routine prediction operations.

## Prediction Workflow

1. Upload an industrial sensor dataset.
2. Inspect the dataset structure and available columns.
3. Map incoming sensor names to the expected feature schema.
4. Validate sensor values and machine types.
5. Check compatibility with the registered model.
6. Handle permitted missing numeric readings using the fitted model imputer.
7. Generate predictions using the integrated prediction engine.
8. Perform anomaly and risk analysis.
9. Generate prediction and rejected-row reports.

## Important Notes

- A model prediction is not proof of an actual equipment failure.
- Prediction quality depends on the training data and input data quality.
- Synthetic datasets are useful for controlled testing but should not be presented as verified industrial failure history.
- Missing or invalid machine types are rejected by the current batch ingestion policy.
- Model artifacts should be versioned and backed up before intentional replacement.
- Do not commit virtual environments, large temporary datasets, generated reports, or unnecessary model backups to Git.

## Future Improvements

- Real-time industrial sensor integration.
- Streaming-based anomaly detection.
- Improved degradation tracking.
- Maintenance scheduling and alerting.
- More robust model monitoring and drift detection.
- Evaluation using verified industrial failure records.
- Deployment and production monitoring.

## Project Objective

To develop a scalable, explainable, and data-driven predictive maintenance system that helps identify abnormal machine behavior, predict possible failures, and support timely maintenance decisions.