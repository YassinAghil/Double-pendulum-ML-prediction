from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from train_rfr import train_model_rfr
from train_svr import train_model_svr

Data_dir = Path(__file__).resolve().parent.parent / "data"
Models_dir = Path(__file__).resolve().parent.parent / "models"
Results_dir = Path(__file__).resolve().parent.parent / "results"
results_path = Results_dir / "model_comparison.txt"


def plot_true_vs_predicted(y_true, y_pred, model_name, output_path):
    plt.figure(figsize=(6, 6))

    plt.scatter(y_true, y_pred, alpha=0.7)

    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect prediction",
    )

    plt.xlabel("True theta2 value")
    plt.ylabel("Predicted theta2 value")
    plt.title(f"{model_name}: True vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_metric_comparison(model_names, metric_values, metric_name, output_path):
    plt.figure(figsize=(6, 4))

    plt.bar(model_names, metric_values)

    plt.ylabel(metric_name)
    plt.title(f"{metric_name} Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    Models_dir.mkdir(exist_ok=True)
    Results_dir.mkdir(exist_ok=True)

    data = np.load(f"{Data_dir}/double_pen_dataset_medium.npz")

    X = data["X"]
    y = data["Y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mse_rfr, r2_rfr, y_pred_rfr, model_rfr = train_model_rfr(
        X_train, y_train, X_test, y_test
    )
    mse_svr, r2_svr, y_pred_svr, model_bundle_svr = train_model_svr(
        X_train, y_train, X_test, y_test
    )

    if r2_svr > r2_rfr:
        best_model_r2 = "SVR"
    else:
        best_model_r2 = "Random Forest"

    if mse_svr < mse_rfr:
        best_model_mse = "SVR"
    else:
        best_model_mse = "Random Forest"

    rfr_plot_path = Results_dir / "true_vs_predicted_rfr.png"
    svr_plot_path = Results_dir / "true_vs_predicted_svr.png"
    mse_plot_path = Results_dir / "model_mse_comparison.png"
    r2_plot_path = Results_dir / "model_r2_comparison.png"

    plot_true_vs_predicted(
        y_test,
        y_pred_rfr,
        "Random Forest",
        rfr_plot_path,
    )
    plot_true_vs_predicted(
        y_test,
        y_pred_svr,
        "SVR",
        svr_plot_path,
    )

    model_names = ["Random Forest", "SVR"]

    plot_metric_comparison(
        model_names,
        [mse_rfr, mse_svr],
        "MSE",
        mse_plot_path,
    )
    plot_metric_comparison(
        model_names,
        [r2_rfr, r2_svr],
        "R^2",
        r2_plot_path,
    )

    results_text = f"""
Model Comparison
----------------

Dataset:
double_pen_dataset_medium.npz

Task:
Use the first 200 time steps of theta1 and theta2 to predict theta2 at time step 500.

Train/Test Split:
80% training, 20% testing
random_state = 42

Random Forest Results:
MSE: {mse_rfr}
R^2: {r2_rfr}

SVR Results:
MSE: {mse_svr}
R^2: {r2_svr}

Best model by R^2:
{best_model_r2}

Best model by MSE:
{best_model_mse}

Saved Plots:
results/true_vs_predicted_rfr.png
results/true_vs_predicted_svr.png
results/model_mse_comparison.png
results/model_r2_comparison.png

Interpretation:
SVR performed better on this generated dataset if it achieved both a lower MSE and a higher R^2.
However, the dataset is limited to a narrow initial-angle range, so these results should be interpreted as a baseline experiment rather than a general solution to chaotic motion prediction.
"""

    print(results_text)

    with open(results_path, "w") as f:
        f.write(results_text)

    model_rfr_path = Models_dir / "random_forest_model_comparison.joblib"
    joblib.dump(model_rfr, model_rfr_path)

    model_svr_path = Models_dir / "svr_model_comparison.joblib"
    joblib.dump(model_bundle_svr, model_svr_path)

    print(f"Saved comparison to: {results_path}")
    print(f"Saved Random Forest model to: {model_rfr_path}")
    print(f"Saved SVR model to: {model_svr_path}")
    print(f"Saved plot to: {rfr_plot_path}")
    print(f"Saved plot to: {svr_plot_path}")
    print(f"Saved plot to: {mse_plot_path}")
    print(f"Saved plot to: {r2_plot_path}")


if __name__ == "__main__":
    main()
