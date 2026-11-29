from sklearn.base import clone

from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
    Perceptron
)

from sklearn.tree import (
    DecisionTreeClassifier,
    ExtraTreeClassifier
)

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    StackingClassifier,
    VotingClassifier
)

from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE , BorderlineSMOTE


base_estimators = [
    ("dt", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    )),
    ("rf", RandomForestClassifier(
        class_weight="balanced",
        n_estimators=100,
        random_state=42
    )),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    ))
]

def get_models(cfg):

    models = {
    "RidgeClassifier": RidgeClassifier(),

    # "SVC": SVC(),

    "KNeighborsClassifier": KNeighborsClassifier(),

    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "ExtraTreeClassifier": ExtraTreeClassifier(),

    "GradientBoostingClassifier": GradientBoostingClassifier(),
    "RandomForestClassifier": RandomForestClassifier(),
    "ExtraTreesClassifier": ExtraTreesClassifier(),
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),

    "AdaBoostClassifier": AdaBoostClassifier(),
    "BaggingClassifier": BaggingClassifier(),

        "StackingClassifier": StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ),
        cv=5,
        n_jobs=-1
    ),

    "VotingClassifier": VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(
                class_weight="balanced",
                max_iter=1000
            )),
            ("rf", RandomForestClassifier(
                class_weight="balanced",
                random_state=42
            )),
            ("extra", ExtraTreesClassifier(
                class_weight="balanced",
                random_state=42
            ))
        ],
        voting="soft",
        n_jobs=-1
    )

    }

    model_dict = {}

    for name, model in models.items():

        params = cfg["models"].get(name, {})

        # Model Only
        model_dict[name] = {
            "model": model,
            "params": params
        }

        # Model + SMOTE
        model_dict[f"{name}_SMOTE"] = {
            "model": Pipeline([
            ("smote", BorderlineSMOTE(random_state=42)),
                ("model", clone(model))
            ]),
            "params": {
                f"model__{key}": value
                for key, value in params.items()
            }
        }

    return model_dict
