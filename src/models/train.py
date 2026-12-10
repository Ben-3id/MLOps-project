from pandas import DataFrame, Series
from sklearn.base import ClassifierMixin
from typing import Dict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import pandas as pd
import os
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV , StratifiedKFold

def get_data(cfg):

    root_path = Path(__file__).parent.parent
    data_path = os.path.join(root_path , cfg['data']['processed_data_path'])

    X_train = pd.read_csv(
        os.path.join(data_path , "X_train_proced.csv")
    )

    X_test = pd.read_csv(
        os.path.join(data_path , "X_test_proced.csv")
    )

    y_train = pd.read_csv(
        os.path.join(data_path , "y_train_proced.csv")
    ).squeeze("columns")

    y_test = pd.read_csv(
        os.path.join(data_path , "y_test_proced.csv")
    ).squeeze("columns")

    return X_train , X_test , y_train, y_test


def train(
        X : DataFrame ,
        y :  DataFrame| Series,
        Model : ClassifierMixin ) -> ClassifierMixin:

    
    Model.fit(X , y)

    return Model


def train_RS(
        X : DataFrame ,
        y :  DataFrame| Series,
        Model : ClassifierMixin ,
        params : Dict) -> RandomizedSearchCV:

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )
    
    search = RandomizedSearchCV(
        estimator=Model,
        param_distributions=params,
        n_iter=10,
        scoring="f1",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    
    
    search.fit(X , y)

    return search


def eval(
        X : DataFrame ,
        y :  DataFrame| Series,
        Model : ClassifierMixin,   
):
    preds = Model.predict(X)

    return {
        "Accuracy": accuracy_score(y, preds),
        "Precision": precision_score(y, preds, pos_label=1, zero_division=0),
        "Recall": recall_score(y, preds, pos_label=1, zero_division=0),
        "F1": f1_score(y, preds, pos_label=1, zero_division=0),
        "Confusion Matrix": confusion_matrix(y, preds).tolist(),
        "Classification Report": classification_report(
            y, preds, zero_division=0
        ),
    }