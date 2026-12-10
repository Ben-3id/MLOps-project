from sklearn.model_selection import train_test_split
import pandas as pd
from ..settings import load_config
from ..utilities import Fillter
from pathlib import Path
import os


def split_and_select_features(X, y, test_size, random_state, threshold):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        shuffle=True,
        random_state=random_state,
        stratify=y,
    )

    selected_X_train = Fillter(X_train.copy(), y_train, threshold=threshold)
    selected_columns = selected_X_train.columns
    selected_X_test = X_test.loc[:, selected_columns].copy()

    return selected_X_train, selected_X_test, y_train, y_test


def main():
    root_path = Path(__file__).parent.parent

    config = load_config()
    data_config = config["data"]

    dist_path = os.path.join(
        root_path,
        data_config["selected_data_path"],
    )

    if not os.path.exists(dist_path):
        os.makedirs(dist_path)

    X = pd.read_csv(
        os.path.join(root_path, data_config["splitted_data_path"], "X_df.csv")
    )

    y = pd.read_csv(
        os.path.join(root_path, data_config["splitted_data_path"], "y_df.csv")
    )

    X_train, X_test, y_train, y_test = split_and_select_features(
        X,
        y,
        test_size=data_config["test_size"],
        random_state=data_config["random_state"],
        threshold=data_config["threshold"],
    )

    X_train.to_csv(os.path.join(dist_path, "X_train_selected.csv"), index=False)
    X_test.to_csv(os.path.join(dist_path, "X_test_selected.csv"), index=False)
    y_train.to_csv(os.path.join(dist_path, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(dist_path, "y_test.csv"), index=False)


if __name__ == "__main__":
    main()