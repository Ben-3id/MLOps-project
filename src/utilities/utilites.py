from sklearn.pipeline import Pipeline , make_pipeline
from sklearn.compose import ColumnTransformer 
from sklearn.base import BaseEstimator , TransformerMixin
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.model_selection import FixedThresholdClassifier
from pandas import DataFrame
import pandas as pd
from typing import List
import joblib
import os
import glob
from pathlib import Path
import subprocess
import time
import webbrowser


def run_ui(src_path):

    process = subprocess.Popen(
        ["uv", "run", "streamlit", "run", "ui_used_ai.py"],
        cwd=src_path,
        creationflags=subprocess.CREATE_NEW_CONSOLE
    )

    return process



# function to get datasets however their name
def get_datasets(cfg) -> List:
    root_path = Path(__file__).parent.parent
    datapath = cfg['data']['raw_path']
    return glob.glob(root_path._str +"/"+ datapath + "*.csv")



# function to classifiy a Features to Categorical and numerical
def get_lists(df):
    """
    return Num Columns , Categorical Columns
    """
    num_cols = df.select_dtypes(include="number").columns.to_list()

    category_cols = df.select_dtypes(include=["object", "category"]).columns.to_list()

    return num_cols, category_cols




# function to filter featrues with corr
def Fillter(X:DataFrame , y:DataFrame , threshold) -> DataFrame :
    """
    ### Feature selector 
    select by correlation `corrwith()` <br>
    Takes X , y  return df
    """

    columns = X.columns.to_list()

    for col in columns:
        value = abs(X[[col]].corrwith(y).to_list()[0])
        if value < threshold:
            X.drop(columns=[col] , inplace=True)

    return X




# Filter Transformer to have ability make it like step in Pipeline
class filter(BaseEstimator , TransformerMixin ,auto_wrap_output_keys=("transform",)):

    def __init__(self , threshold:float = 0.1):
        self.threshold = threshold

    def fit(self , example , y):
        self.selected_cols_ = []
        for col in example.columns:
            if example[[col]].corrwith(y).abs().to_list()[0] > self.threshold:
                self.selected_cols_.append(col)
        return self

    def transform(self , example):
        return example[self.selected_cols_]




class TargetPipeline(BaseEstimator , TransformerMixin):

    def __init__(self , pipeline ):

        self.pipeline = pipeline

        self.encoder = OneHotEncoder(
            drop= "if_binary" ,
            sparse_output= False ,
            handle_unknown= "ignore"
        ).set_output(transform="pandas")

    def fit(self , X , y):

        self.pipeline.fit(X , y)
        self.encoder.fit(y)

        return self

    def transform(self , X , y = None):

        newX = self.pipeline.transform(X)

        if y is not None:
            newy = self.encoder.transform(y)
            return newX , newy
        return newX




def Create_preprocessor( example ) :
    """ ## Inputs
    `X` ,`y` Prepare them For Training 
    ## outputs 
    X_train """

    feature_engineer = BankFeatureEngineer()
    engineered_example = feature_engineer.transform(example)

    num_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    category_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"),
    )
    num_columns , category_columns = get_lists(engineered_example)


    column_pipe = ColumnTransformer(
    [
        ("Category" , category_pipeline , category_columns ) ,
        ("num" , num_pipeline , num_columns )  
    ] , remainder="passthrough"
).set_output(transform="pandas")

    pipe = Pipeline([
        ("feature_engineer", feature_engineer),
        ("preprocessor", column_pipe),
    ])

    processor = TargetPipeline(pipe)

    return processor




class Preprocess(BaseEstimator , TransformerMixin):
    def __init__( self , cfg , example=None):
        self.example = example
        self.cfg = cfg

        self.pipeline_path = os.path.join(
                self.cfg["data"]["pipeline_path"],
                self.cfg["data"]["pipeline_name"]
                        )

        if os.path.exists( self.pipeline_path ) and self.example is None:
            
            self.pipe = joblib.load(self.pipeline_path)
        else : 
            os.makedirs(self.cfg['data']["pipeline_path"] , exist_ok=True)
            self.pipe = Create_preprocessor(self.example)


    def fit(self , X:DataFrame , y:DataFrame ):

        self.pipe.fit(X,y)
        
        joblib.dump( self.pipe , self.pipeline_path )
        return self

    def transform(self , X:DataFrame , y:DataFrame = None):
        return self.pipe.transform(X , y)




class ThresholdOptimizer:

    def __init__(
        self,
        metric="f1",
        min_recall=0.80,
        min_precision=None,
        default_threshold=0.5,
    ):
        self.metric = metric
        self.min_recall = min_recall
        self.min_precision = min_precision
        self.default_threshold = default_threshold

        self.best_threshold = default_threshold
        self.best_score = 0.0

    def fit(self, y_true, y_proba):

        precision, recall, thresholds = (
            precision_recall_curve(y_true, y_proba)
        )

        precision = precision[:-1]
        recall = recall[:-1]
        if not np.any(np.isclose(thresholds, self.default_threshold)):
            default_predictions = np.asarray(y_proba) >= self.default_threshold
            precision = np.append(
                precision,
                precision_score(y_true, default_predictions, pos_label=1, zero_division=0),
            )
            recall = np.append(
                recall,
                recall_score(y_true, default_predictions, pos_label=1, zero_division=0),
            )
            thresholds = np.append(thresholds, self.default_threshold)

        f1_scores = (
            2 * precision * recall
            / (precision + recall + 1e-10)
        )

        if self.metric == "f1":
            scores = f1_scores

        elif self.metric == "precision":
            scores = precision

        elif self.metric == "recall":
            scores = recall

        else:
            raise ValueError("Unsupported metric")

        # Apply constraints
        valid = np.ones(len(thresholds), dtype=bool)

        if self.min_recall is not None:
            valid &= recall >= self.min_recall

        if self.min_precision is not None:
            valid &= precision >= self.min_precision

        if not np.any(valid):
            raise ValueError(
                "No threshold satisfies the given constraints"
            )

        valid_scores = np.where(valid, scores, -np.inf)

        best_idx = np.argmax(valid_scores)

        self.best_threshold = thresholds[best_idx]
        self.best_score = scores[best_idx]

        self.best_precision = precision[best_idx]
        self.best_recall = recall[best_idx]
        self.best_f1 = f1_scores[best_idx]

        return self

    def get_threshold(self):
        return self.best_threshold


class BankFeatureEngineer(BaseEstimator, TransformerMixin, auto_wrap_output_keys=("transform",)):

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _to_binary(series):
        return (
            series.astype(str)
            .str.lower()
            .map({"yes": 1, "no": 0, "true": 1, "false": 0})
            .fillna(0)
            .astype(int)
        )

    def transform(self, X):
        X = X.copy()

        # ---------------------------------
        # 1. Customer Demographics
        # ---------------------------------
        if "age" in X.columns:

            X["age_group"] = pd.cut(
                X["age"],
                bins=[0, 24, 35, 50, 60, np.inf],
                labels=[
                    "young",
                    "early_career",
                    "middle_age",
                    "mature",
                    "senior"
                ]
            )

            X["is_young"] = (X["age"] < 25).astype(int)
            X["is_senior"] = (X["age"] >= 60).astype(int)

        # ---------------------------------
        # 2. Financial Behavior
        # ---------------------------------
        loan_cols = [
            col for col in ["housing", "loan"]
            if col in X.columns
        ]

        if loan_cols:
            loan_matrix = pd.DataFrame(
                {
                    col: self._to_binary(X[col])
                    for col in loan_cols
                },
                index=X.index
            )

            X["loan_count"] = loan_matrix.sum(axis=1)
            X["has_any_loan"] = (
                X["loan_count"] > 0
            ).astype(int)

        if "balance" in X.columns:

            balance = pd.to_numeric(
                X["balance"], errors="coerce"
            )

            X["balance_log"] = (
                np.sign(balance) *
                np.log1p(np.abs(balance))
            )

            X["negative_balance"] = (
                balance < 0
            ).astype(int)

            X["zero_balance"] = (
                balance == 0
            ).astype(int)

        # ---------------------------------
        # 3. Campaign Behavior
        # ---------------------------------
        if "campaign" in X.columns:

            campaign = pd.to_numeric(
                X["campaign"], errors="coerce"
            )

            X["campaign_log"] = np.log1p(
                campaign.clip(lower=0)
            )

            X["high_campaign_pressure"] = (
                campaign > 3
            ).astype(int)

        if "previous" in X.columns:

            previous = pd.to_numeric(
                X["previous"], errors="coerce"
            )

            X["previous_log"] = np.log1p(
                previous.clip(lower=0)
            )

        if {"campaign", "previous"}.issubset(X.columns):

            X["total_contacts"] = (
                pd.to_numeric(X["campaign"], errors="coerce")
                +
                pd.to_numeric(X["previous"], errors="coerce")
            )

        # ---------------------------------
        # 4. Previous Campaign History
        # ---------------------------------
        if "pdays" in X.columns:

            pdays = pd.to_numeric(
                X["pdays"], errors="coerce"
            )

            never_contacted = pdays.isin([-1, 999])

            X["never_contacted"] = (
                never_contacted.astype(int)
            )

            X["days_since_contact"] = (
                pdays.mask(never_contacted, np.nan)
            )

        if "previous" in X.columns:

            X["contacted_before"] = (
                pd.to_numeric(
                    X["previous"], errors="coerce"
                ).fillna(0) > 0
            ).astype(int)

        if "poutcome" in X.columns:

            outcome = (
                X["poutcome"]
                .astype(str)
                .str.lower()
            )

            X["previous_success"] = (
                outcome == "success"
            ).astype(int)

            X["previous_failure"] = (
                outcome == "failure"
            ).astype(int)

            X["previous_campaign_known"] = (
                ~outcome.isin(["unknown", "nonexistent"])
            ).astype(int)

        # ---------------------------------
        # 5. Temporal Features
        # ---------------------------------
        if "month" in X.columns:

            month_map = {
                month: i
                for i, month in enumerate(
                    [
                        "jan", "feb", "mar", "apr",
                        "may", "jun", "jul", "aug",
                        "sep", "oct", "nov", "dec"
                    ],
                    start=1
                )
            }

            month_num = (
                X["month"]
                .astype(str)
                .str.lower()
                .map(month_map)
            )

            X["month_sin"] = np.sin(
                2 * np.pi * month_num / 12
            )

            X["month_cos"] = np.cos(
                2 * np.pi * month_num / 12
            )

        if "day_of_week" in X.columns:

            day_map = {
                day: i
                for i, day in enumerate(
                    ["mon", "tue", "wed", "thu", "fri"]
                )
            }

            day_num = (
                X["day_of_week"]
                .astype(str)
                .str.lower()
                .map(day_map)
            )

            X["day_sin"] = np.sin(
                2 * np.pi * day_num / 5
            )

            X["day_cos"] = np.cos(
                2 * np.pi * day_num / 5
            )

        return X
