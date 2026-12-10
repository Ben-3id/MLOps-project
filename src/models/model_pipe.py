import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import FixedThresholdClassifier, cross_val_predict

from .eval_artifacts import log_evaluation_artifacts
from .models import get_models
from .train import get_data, train_RS
from ..settings import load_config
from ..utilities.utilites import ThresholdOptimizer


def run_experiment():
    cfg = load_config()
    model_dict = get_models(cfg)
    X_train, X_test, y_train, y_test = get_data(cfg)

    train_eval_data = X_train.copy()
    train_eval_data["target"] = y_train.to_numpy().ravel()
    test_eval_data = X_test.copy()
    test_eval_data["target"] = y_test.to_numpy().ravel()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    best_model = None
    best_model_name = None
    best_model_score = float("-inf")
    best_model_info = None
    comparison_rows = []
    candidate_run_ids = []

    for model_name, model_config in model_dict.items():
        model = model_config["model"]
        params = model_config["params"]

        with mlflow.start_run(run_name=model_name) as active_run:
            search = train_RS(X_train, y_train, model, params)
            best_estimator = search.best_estimator_
            logged_params = model.get_params()
            logged_params.update(search.best_params_)
            mlflow.log_params(logged_params)

            if hasattr(best_estimator, "predict_proba"):
                response_method = "predict_proba"
            elif hasattr(best_estimator, "decision_function"):
                response_method = "decision_function"
            else:
                raise ValueError(
                    f"{model_name} supports neither predict_proba nor decision_function."
                )

            oof_scores = cross_val_predict(
                best_estimator,
                X_train,
                y_train,
                cv=search.cv,
                method=response_method,
                n_jobs=1,
            )
            if response_method == "predict_proba":
                classes = list(best_estimator.classes_)
                if 1 not in classes:
                    raise ValueError(
                        f"{model_name} does not contain the positive class."
                    )
                oof_scores = oof_scores[:, classes.index(1)]
            else:
                oof_scores = np.asarray(oof_scores).ravel()

            optimizer = ThresholdOptimizer(
                min_recall=cfg['model']['target_min_recall'],
                default_threshold=cfg['model']['default_threshold'] if response_method == "predict_proba" else 0.0,
            )
            optimizer.fit(y_train, oof_scores)

            thresholded_model = FixedThresholdClassifier(
                estimator=best_estimator,
                threshold=optimizer.get_threshold(),
                pos_label=1,
                response_method=response_method,
            )
            thresholded_model.fit(X_train, y_train)

            train_predictions = thresholded_model.predict(X_train)
            train_f1 = float(
                f1_score(y_train, train_predictions, pos_label=1, zero_division=0)
            )
            test_predictions = thresholded_model.predict(X_test)
            test_f1 = float(
                f1_score(y_test, test_predictions, pos_label=1, zero_division=0)
            )

            mlflow.log_metrics(
                {
                    "cv_f1_at_default_threshold": float(search.best_score_),
                    "cv_f1_at_oof_threshold": float(optimizer.best_f1),
                    "cv_recall_at_selected_threshold": float(optimizer.best_recall),
                    "decision_threshold": float(optimizer.get_threshold()),
                    "train_f1_at_selected_threshold": train_f1,
                    "test_f1_at_selected_threshold": test_f1,
                    "train_test_f1_gap": train_f1 - test_f1,
                }
            )

            model_info = mlflow.sklearn.log_model(
                sk_model=thresholded_model,
                name=model_name,
                registered_model_name=model_name,
                serialization_format="cloudpickle",
            )

            mlflow.models.evaluate(
                model=model_info.model_uri,
                data=train_eval_data,
                targets="target",
                model_type="classifier",
                evaluator_config={"metric_prefix": "train_"},
            )
            mlflow.models.evaluate(
                model=model_info.model_uri,
                data=test_eval_data,
                targets="target",
                model_type="classifier",
                evaluator_config={"metric_prefix": "test_"},
            )

            log_evaluation_artifacts(
                model=thresholded_model,
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )

            candidate_score = float(optimizer.best_f1)
            comparison_rows.append(
                {
                    "model_name": model_name,
                    "run_id": active_run.info.run_id,
                    "cv_f1_at_default_threshold": float(search.best_score_),
                    "oof_f1": candidate_score,
                    "oof_recall": float(optimizer.best_recall),
                    "train_f1": train_f1,
                    "test_f1": test_f1,
                    "train_test_f1_gap": train_f1 - test_f1,
                    "test_precision": float(
                        precision_score(
                            y_test, test_predictions, pos_label=1, zero_division=0
                        )
                    ),
                    "test_recall": float(
                        recall_score(
                            y_test, test_predictions, pos_label=1, zero_division=0
                        )
                    ),
                    "decision_threshold": float(optimizer.get_threshold()),
                }
            )
            candidate_run_ids.append(active_run.info.run_id)

            if candidate_score > best_model_score:
                best_model = thresholded_model
                best_model_name = model_name
                best_model_score = candidate_score
                best_model_info = {
                    "run_id": active_run.info.run_id,
                    "oof_f1": candidate_score,
                    "oof_recall": float(optimizer.best_recall),
                    "threshold": float(optimizer.get_threshold()),
                }

    if best_model is None or best_model_name is None or best_model_info is None:
        raise RuntimeError("Training completed without producing a selectable model.")

    output_dir = Path(__file__).parent / "dumps"
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_dir / "best_model.pkl")

    comparison_path = output_dir / "model_comparison.csv"
    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["oof_f1", "oof_recall"], ascending=False
    )
    comparison.to_csv(comparison_path, index=False)

    client = MlflowClient(tracking_uri=cfg["mlflow"]["tracking_uri"])
    for run_id in candidate_run_ids:
        client.log_artifact(run_id, str(comparison_path), artifact_path="eval")

    best_model_info["model_name"] = best_model_name
    with (output_dir / "best_model.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(best_model_info, metadata_file, indent=2)

    return best_model_info


if __name__ == "__main__":
    run_experiment()
