from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

Data_dir = Path(__file__).resolve().parent.parent / "data"
Model_dir = Path(__file__).resolve().parent.parent / "models"


def load_data():
    data = np.load(f"{Data_dir}/double_pen_dataset_medium.npz")

    X = data["X"]
    y = data["Y"]

    return X, y


def train_model_svr(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVR(kernel="rbf", C=10.0, epsilon=0.01).fit(X_train_scaled, y_train)

    ## y_pred roughly = f(X_test_scaled)
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    model_bundle = {
        "scaler": scaler,
        "model": model,
    }

    return mse, r2, y_pred, model_bundle


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mse, r2, y_pred, model_bundle = train_model_svr(X_train, y_train, X_test, y_test)

    joblib.dump(model_bundle, Model_dir / "svr_model.joblib")

    print("SVR Resluts:")
    print(f"MSE: {mse}")
    print(f"R^2: {r2}")
    print(f"True: {y_test}")
    print(f"Pred: {y_pred}")


if __name__ == "__main__":
    main()
