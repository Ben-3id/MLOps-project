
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

from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB

from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


RANDOM_STATE = 42


def get_models(cfg):

    # ==================================
    # Stacking Base Estimators
    # ==================================

    base_estimators = [
        (
            "dt",
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=15,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        ),

        (
            "rf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=10,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    ]

    # ==================================
    # Model Definitions
    # ==================================

    models = {

        # "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
        #     random_state=RANDOM_STATE
        # ),

        # "CatBoostClassifier": CatBoostClassifier(
        #     iterations=400,
        #     depth=6,
        #     learning_rate=0.05,
        #     l2_leaf_reg=3,
        #     random_strength=1,
        #     auto_class_weights="Balanced",
        #     border_count=128,
        #     random_seed=RANDOM_STATE,
        #     thread_count=1,
        #     verbose=False,
        #     allow_writing_files=False,
        # ),

        # "BaggingClassifier": BaggingClassifier(
        #     estimator=DecisionTreeClassifier(
        #         class_weight="balanced",
        #         random_state=RANDOM_STATE
        #     ),
        #     random_state=RANDOM_STATE,
        #     n_jobs=-1
        # ),

        # ==================================
        # Stacking
        # ==================================

        "StackingClassifier": StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(
                C=0.1,
                max_iter=1000
            ),
            passthrough=True,
            cv=5,
            n_jobs=-1
        ),

        # ==================================
        # Voting
        # ==================================

        # "VotingClassifier": VotingClassifier(
        #     estimators=[
        #         (
        #             "lr",
        #             LogisticRegression(
        #                 max_iter=2000
        #             )
        #         ),

        #         (
        #             "rf",
        #             RandomForestClassifier(
        #                 random_state=RANDOM_STATE,
        #                 n_jobs=1
        #             )
        #         ),

        #         (
        #             "extra",
        #             ExtraTreesClassifier(
        #                 random_state=RANDOM_STATE,
        #                 n_jobs=1
        #             )
        #         )
        #     ],
        #     voting="soft",
        #     n_jobs=-1
        # )
    }

    for name, defaults in cfg.get("model_defaults", {}).items():
        if name not in models:
            raise ValueError(f"No model definition found for defaults: {name}.")
        models[name].set_params(**defaults)

    # ==================================
    # Scaling
    # ==================================

    scaled_models = {
        "LogisticRegression",
        "RidgeClassifier",
        "SGDClassifier",
        "Perceptron",
        "LinearSVC",
        "KNeighborsClassifier"
    }

    model_dict = {}

    # ==================================
    # Model + SMOTE Pipelines
    # ==================================

    for name, model in models.items():

        params = cfg["models"].get(name)
        if not params:
            raise ValueError(f"No hyperparameter grid configured for {name}.")

        # Original model
        model_dict[name] = {
            "model": clone(model),
            "params": params
        }

        # Clone for SMOTE
        smote_model = clone(model)
        imbalance_params = {"auto_class_weights", "scale_pos_weight"}
        if isinstance(smote_model, CatBoostClassifier):
            catboost_params = smote_model.get_params()
            catboost_params.pop("auto_class_weights", None)
            smote_model = CatBoostClassifier(**catboost_params)

        # Remove class_weight when using SMOTE
        weight_params = {
            key: None
            for key in smote_model.get_params(deep=True)
            if key.endswith("class_weight") or key == "scale_pos_weight"
        }

        if weight_params:
            smote_model.set_params(**weight_params)

        # Remove class_weight from SMOTE search space
        smote_params = {
            key: value
            for key, value in params.items()
            if not key.endswith("class_weight") and key not in imbalance_params
        }

        # Prefix model parameters
        pipeline_params = {
            f"model__{key}": value
            for key, value in smote_params.items()
        }

        steps = []

        if name in scaled_models:
            steps.append(
                ("scaler", StandardScaler(with_mean=False))
            )

        steps.extend([
            (
                "smote",
                SMOTETomek(
                    random_state=RANDOM_STATE,
                )
            ),
            ("model", smote_model)
        ])

        model_dict[f"{name}_SMOTE"] = {
            "model": Pipeline(steps),
            "params": pipeline_params
        }

    return model_dict
