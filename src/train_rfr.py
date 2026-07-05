from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

Data_dir = Path(__file__).resolve().parent.parent / "data"
Model_dir = Path(__file__).resolve().parent.parent / "models"


def load_data():
    data = np.load(f"{Data_dir}/double_pen_dataset_medium.npz")

    X = data["X"]
    y = data["Y"]
    return X, y


def train_model_rfr(X_train, y_train, X_test, y_test):
    model = RandomForestRegressor(n_estimators=200, random_state=42).fit(
        X_train, y_train
    )
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mse, r2, y_pred, model


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mse, r2, y_pred, model = train_model_rfr(X_train, y_train, X_test, y_test)

    joblib.dump(model, Model_dir / "rfr_model.joblib")

    print("RFR Resluts:")
    print(f"MSE: {mse}")
    print(f"R^2: {r2}")
    print(f"True: {y_test}")
    print(f"Pred: {y_pred}")


if __name__ == "__main__":
    main()
