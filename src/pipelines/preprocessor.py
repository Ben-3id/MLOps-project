import pandas as pd
from ..settings import load_config
from ..utilities import Preprocess
from pathlib import Path
import os

def main():
    root_path = Path(__file__).parent.parent

    config = load_config()

    dist_path = os.path.join(
        root_path,
        config["data"]["processed_data_path"],
    )
    selected_path = os.path.join(
        root_path,
        config["data"]["selected_data_path"],
    )

    X_train = pd.read_csv(os.path.join(selected_path, "X_train_selected.csv"))
    X_test = pd.read_csv(os.path.join(selected_path, "X_test_selected.csv"))
    y_train = pd.read_csv(os.path.join(selected_path, "y_train.csv"))
    y_test = pd.read_csv(os.path.join(selected_path, "y_test.csv"))

    os.makedirs(dist_path, exist_ok=True)

    processor = Preprocess(config , X_train.sample(5))

    processor.fit(X_train , y_train)

    X_train_proced , y_train_proced  = processor.transform(X_train ,y_train)

    X_train_proced.to_csv(os.path.join(dist_path , "X_train_proced.csv"),index= False)
    
    y_train_proced.to_csv(os.path.join(dist_path , "y_train_proced.csv"),index= False)

    X_test_proced  , y_test_proced  = processor.transform( X_test , y_test )

    X_test_proced.to_csv(os.path.join(dist_path , "X_test_proced.csv") ,index= False)
    
    y_test_proced.to_csv(os.path.join(dist_path , "y_test_proced.csv") ,index= False)




if __name__ == "__main__":
    main()