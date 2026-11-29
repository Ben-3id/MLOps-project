import mlflow
import pandas as pd
from .eval_artifacts import log_evaluation_artifacts
from .models import get_models
from .train import get_data, train_RS
from ..settings import load_config
from ..utilities.utilites import ThresholdOptimizer
from sklearn.model_selection import FixedThresholdClassifier

def run_experiment():

    cfg = load_config()
    model_dict = get_models(cfg)
    X_train , X_test , y_train, y_test = get_data(cfg)

    train_eval_data = X_train.copy()
    train_eval_data["target"] = y_train.to_numpy().ravel()
    test_eval_data = X_test.copy() 
    test_eval_data["target"] = y_test.to_numpy().ravel()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    optimizer = ThresholdOptimizer()

    for model_name , dict in model_dict.items():

        model = dict['model']
        params = dict['params']
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(model.get_params())

            trained_model = train_RS(X_train.squeeze() , y_train.squeeze() , model  , params)

            if hasattr(trained_model, "predict_proba"):
                y_proba = trained_model.predict_proba(X_train)[:, 1]

                optimizer.fit(y_train , y_proba)
                threshold = optimizer.get_threshold()

                trained_model = FixedThresholdClassifier(
                    estimator= trained_model ,
                    threshold=threshold ,
                    response_method="predict_proba"
                )

             

            model_info = mlflow.sklearn.log_model(
                    sk_model=trained_model,
                    name=model_name,
                    registered_model_name=model_name,
                    serialization_format="cloudpickle",
                    )


            mlflow.models.evaluate(
                    model=model_info.model_uri,
                    data=train_eval_data,
                    targets="target",
                    model_type="classifier",
                    evaluator_config={
                        "metric_prefix": "train_"
                    },
                )

            # Evaluate on the test dataset


            mlflow.models.evaluate(
                    model=model_info.model_uri,
                    data=test_eval_data,
                    targets="target",
                    model_type="classifier",
                    evaluator_config={
                        "metric_prefix": "test_"
                    },
            )

            log_evaluation_artifacts(
                model=trained_model,
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )
                    


if __name__ == "__main__":
    run_experiment()