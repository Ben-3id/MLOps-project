# MLOps Project

An experimental machine-learning workflow for the Bank Marketing dataset. The repository combines data preparation with DVC, model experiments and artifact tracking with MLflow, and a FastAPI/Streamlit prediction example.

## Project workflow

The DVC pipeline in [`dvc.yaml`](dvc.yaml) defines four stages:

1. **Splitting** — reads CSV files from `src/data/raw/` and separates the configured target (`y`) from the features.
2. **Feature selection** — filters features using their correlation with the target.
3. **Preprocessing** — makes a train/test split, encodes the target, preprocesses features, and saves the fitted preprocessor.
4. **Training** — trains candidate scikit-learn models and records models and evaluation results in MLflow.

The input dataset currently in the repository is `src/data/raw/bank-full.csv`. Pipeline settings, including the target, split size, random seed, and feature-selection threshold, are in [`src/config/config.yaml`](src/config/config.yaml).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/data/raw/` | Raw input dataset |
| `src/data/splitted/` | Feature and target data |
| `src/data/selected/` | Selected features and target |
| `src/data/processed/` | Preprocessed train/test data |
| `src/pipelines/` | DVC data-processing stages |
| `src/models/` | Candidate models, training, and experiment logging |
| `src/routes/api.py` | FastAPI routes |
| `src/ui_used_ai.py` | Streamlit UI example |
| `src/notebooks/` | Exploratory analysis and data profiling |

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)

Install the project and development dependencies:

```shell
uv sync
```

## Run the data and training pipeline

Start the MLflow tracking server in one terminal:

```shell
uv run mlflow server --host 127.0.0.1 --port 5000
```

Then run the DVC pipeline from the repository root in another terminal:

```shell
uv run dvc repro
```

The pipeline writes intermediate data under `src/data/`, the fitted preprocessor to `src/models/dumps/preprocessor.pkl`, the selected threshold-tuned model to `src/models/dumps/best_model.pkl`, and a ranked candidate comparison to `src/models/dumps/model_comparison.csv`. Model metadata is written to `src/models/dumps/best_model.json`. Every candidate run includes the comparison CSV and evaluation reports in MLflow. Open `http://127.0.0.1:5000` to view the MLflow UI.

To run only the data-preparation stages, use:

```shell
uv run dvc repro splitting feature_selecting preprocessing
```

## API and UI

After running the DVC pipeline, start the FastAPI application:

```shell
uv run uvicorn src.main:app --host 127.0.0.1 --port 8000
```

The application loads the saved best model and fitted preprocessor at startup and launches the Streamlit website. The website is available at `http://127.0.0.1:8501`, the API health check at `http://127.0.0.1:8000/health`, and interactive API documentation at `http://127.0.0.1:8000/docs`. If the trained artifacts are missing, the health check reports the model as unavailable and predictions return HTTP 503; run the training pipeline first.

The API and website use the Bank Marketing feature schema and report a positive-class probability when supported by the selected estimator. The MLflow model-loading form remains available for loading a different run.

## Model selection and metrics

All configured classifier families, including decision-function-only estimators, are evaluated. Hyperparameter search targets positive-class F1; thresholds are calibrated from out-of-fold training scores with at least 0.80 positive-class recall. The saved best model is selected by out-of-fold F1, not test-set performance. Feature importance uses native values when available and permutation importance otherwise. Evaluation reports positive-class precision, recall, and F1 so the minority subscription class is visible.

## Raw data issues (`src/data/raw/bank-full.csv`)

Reading `src/data/raw/bank-full.csv` (45,211 rows × 17 columns) highlights several data characteristics that the pipeline must handle:

- **Semicolon delimiter (`;`)** — `bank-full.csv` is semicolon-separated rather than comma-separated, so [`src/pipelines/splitter.py`](src/pipelines/splitter.py) reads it with `sep=";"`.
- **Severe class imbalance** — Target `y` has **39,922 `no` (88.3%)** vs. **5,289 `yes` (11.7%)** (~7.55:1). A majority-class baseline already achieves ~88.3% accuracy, so raw accuracy alone is misleading and F1, Recall, Precision, ROC-AUC, and PR-AUC are needed.
- **Hidden missing values (`"unknown"` and `-1`)** — While `df.isna()` reports `0` nulls, missing information is encoded as strings/sentinels:
  - `poutcome`: **36,959** `"unknown"` (81.7%)
  - `contact`: **13,020** `"unknown"` (28.8%)
  - `education`: **1,857** `"unknown"` (4.1%)
  - `job`: **288** `"unknown"` (0.6%)
  - `pdays == -1`: **36,954** rows (81.7% never previously contacted; `BankFeatureEngineer` converts these to `never_contacted` + `NaN` in `days_since_contact`, which `SimpleImputer` handles)
- **Post-call `duration` leakage** — `duration` is only known after a call finishes; dropping it in feature selection avoids unrealistic target leakage and yields a realistic ~0.80 test ROC-AUC.

## Latest evaluation results (`StackingClassifier`)

Run ID: [`c4f33376d7b94147a22a6c9d44a5c58c`](http://localhost:5000/#/experiments/9/runs/c4f33376d7b94147a22a6c9d44a5c58c/model-metrics) · Model ID: [`m-cfd77aa234d540a39bb297fc3e6551b4`](http://localhost:5000/#/experiments/9/models/m-cfd77aa234d540a39bb297fc3e6551b4)

### Train vs. Test metrics & generalization gap

| Metric | Train (40,689 rows) | Test (4,522 rows) | Train − Test Gap |
| --- | --- | --- | --- |
| **Accuracy** (`accuracy_score` / `score`) | `0.8691` (86.91%) | `0.8640` (86.40%) | `0.0051` |
| **F1** (`f1_at_selected_threshold` / `f1_score`) | `0.4933` | `0.4721` | `0.0212` |
| **Precision** | `0.4507` | `0.4324` | `0.0183` |
| **Recall** | `0.5450` | `0.5198` | `0.0251` |
| **ROC-AUC** | `0.8244` | `0.7998` | `0.0246` |
| **PR-AUC** (`precision_recall_auc`) | `0.4829` | `0.4228` | `0.0600` |
| **Log Loss** | `0.2757` | `0.2890` | `-0.0133` |

### Threshold calibration & confusion matrix

- **Threshold tuning:** Calibrating the decision threshold from `0.50` to **`0.1947`** improved CV F1 from **`0.3173`** (`cv_f1_at_default_threshold`) to **`0.4726`** (`cv_f1_at_oof_threshold`) with **`0.5122`** OOF recall (`test_best_f1_threshold`: `0.1774` → F1 `0.4740`).
- **Low overfitting:** The train/test F1 gap is **`0.0212`** and the ROC-AUC gap is **`0.0246`**, showing stable generalization.
- **Confusion matrix counts:**
  - **Train:** TP = `2,594`, FP = `3,162`, FN = `2,166`, TN = `32,767`
  - **Test:** TP = `275`, FP = `361`, FN = `254`, TN = `3,632`
