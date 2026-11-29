from sklearn.pipeline import Pipeline , make_pipeline
from sklearn.compose import ColumnTransformer 
from sklearn.base import BaseEstimator , TransformerMixin
from sklearn.metrics import precision_recall_curve
import numpy as np
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.model_selection import FixedThresholdClassifier
from pandas import DataFrame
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

    num_pipeline = make_pipeline( StandardScaler() )
    category_pipeline = make_pipeline( OneHotEncoder(drop="if_binary", sparse_output=False,handle_unknown="ignore") )
    num_columns , category_columns = get_lists(example)


    column_pipe = ColumnTransformer(
    [
        ("Category" , category_pipeline , category_columns ) ,
        ("num" , num_pipeline , num_columns )  
    ] , remainder="passthrough"
)

    pipe = Pipeline([
        ( "preprocessor ", column_pipe) , 
    ]).set_output(transform="pandas")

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

        if os.path.exists( self.pipeline_path ):
            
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
        min_precision=None
    ):
        self.metric = metric
        self.min_recall = min_recall
        self.min_precision = min_precision

        self.best_threshold = 0.5
        self.best_score = 0.0

    def fit(self, y_true, y_proba):

        precision, recall, thresholds = (
            precision_recall_curve(y_true, y_proba)
        )

        f1_scores = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-10)
        )

        if self.metric == "f1":
            scores = f1_scores

        elif self.metric == "precision":
            scores = precision[:-1]

        elif self.metric == "recall":
            scores = recall[:-1]

        else:
            raise ValueError("Unsupported metric")

        # Apply constraints
        valid = np.ones(len(thresholds), dtype=bool)

        if self.min_recall is not None:
            valid &= recall[:-1] >= self.min_recall

        if self.min_precision is not None:
            valid &= precision[:-1] >= self.min_precision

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
