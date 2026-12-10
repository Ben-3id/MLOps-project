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
