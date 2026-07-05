from pathlib import Path

import numpy as np

from simulate import run_sim

t_in = 200
t_out = 500

theta1_vals = np.radians(np.linspace(110, 130, 15))
theta2_vals = np.radians(np.linspace(80, 100, 15))

# list of targets

Data_dir = Path(__file__).parent.parent / "data"
Data_dir.exists()


def build_dataset(
    filename,
    theta1_min_deg,
    theta1_max_deg,
    theta2_min_deg,
    theta2_max_deg,
    grid_size,
    t_in=200,
    t_out=500,
):
    theta1_vals = np.radians(np.linspace(theta1_min_deg, theta1_max_deg, grid_size))
    theta2_vals = np.radians(np.linspace(theta2_min_deg, theta2_max_deg, grid_size))
    X = []  # list of feature vectors
    Y = []

    for theta1_init in theta1_vals:
        for theta2_init in theta2_vals:
            # run simulation for each value
            theta1_arr, theta2_arr = run_sim(theta1_init, theta2_init)

            # take early part as features
            theta1_early = theta1_arr[:t_in]  # first 200 points
            theta2_early = theta2_arr[:t_in]

            # concatenate into one feature vector x
            x = np.concatenate([theta1_early, theta2_early])  # shape (400,)

            # target = θ2 at future time index t_out
            target = theta2_arr[t_out]

            # store in lists
            X.append(x)
            Y.append(target)

    X = np.array(X)
    Y = np.array(Y)
    output_path = Data_dir / filename
    np.savez(output_path, X=X, Y=Y)

    print(f"Saved dataset to {output_path}")
    print("X shape:", X.shape)
    print("y shape:", Y.shape)


if __name__ == "__main__":
    build_dataset(
        filename="double_pen_dataset_small.npz",
        theta1_min_deg=110,
        theta1_max_deg=130,
        theta2_min_deg=80,
        theta2_max_deg=100,
        grid_size=8,
    )

    build_dataset(
        filename="double_pen_dataset_medium.npz",
        theta1_min_deg=110,
        theta1_max_deg=130,
        theta2_min_deg=80,
        theta2_max_deg=100,
        grid_size=15,
    )
