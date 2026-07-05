# Double Pendulum Simulation

A Python project that simulates a double pendulum using fourth-order Runge-Kutta numerical integration, animates the motion with Matplotlib, generates supervised learning datasets from the simulation, and compares two machine learning regressors for short-term future-angle prediction.

The machine learning task is:

> Use the first 200 simulated values of $\theta_1$ and $\theta_2$ to predict $\theta_2$ at time index 500.

With the default time step $h = 0.005$, this means:

- input window: first 1.0 second of motion;
- prediction target: $\theta_2$ at 2.5 seconds.

---

## Features

- Double pendulum physics simulation.
- Fourth-order Runge-Kutta numerical integration.
- Interactive Matplotlib animation with sliders for initial angles.
- Dataset generation from simulated trajectories.
- Random Forest regression baseline.
- Support Vector Regression model with feature scaling.
- Fair model comparison using the same dataset and train/test split.
- Saved model metrics, trained models, and evaluation plots.
- Detailed maths and code explanation in `PROJECT_DEEP_DIVE.md`.

---

## Project structure

```text
.
├── README.md
├── PROJECT_DEEP_DIVE.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── simulate.py
│   ├── build_dataset.py
│   ├── train_rfr.py
│   ├── train_svr.py
│   └── compare_models.py
├── data/
│   ├── double_pen_dataset_small.npz
│   └── double_pen_dataset_medium.npz
├── models/
│   ├── random_forest_model.joblib
│   └── svr_model.joblib
└── results/
    ├── model_comparison.txt
    ├── true_vs_predicted_rfr.png
    ├── true_vs_predicted_svr.png
    ├── model_mse_comparison.png
    └── model_r2_comparison.png
```

---

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Usage

### Run the simulation

```bash
python src/simulate.py
```

This opens an interactive Matplotlib animation. The sliders change the initial angles and regenerate the trajectory.

### Regenerate datasets

```bash
python src/build_dataset.py
```

This creates:

```text
data/double_pen_dataset_small.npz
data/double_pen_dataset_medium.npz
```

### Train the Random Forest model

```bash
python src/train_rfr.py
```

### Train the SVR model

```bash
python src/train_svr.py
```

### Compare both models

```bash
python src/compare_models.py
```

This trains both models using the same split, saves their trained versions, writes a comparison text file, and creates evaluation plots.

---

## Current results

Using `double_pen_dataset_medium.npz`, an 80/20 train/test split, and `random_state = 42`:

| Model | MSE | R² |
|---|---:|---:|
| Random Forest | 0.0029136639169759855 | 0.9874776770921122 |
| SVR | 0.00004882865585394663 | 0.9997901445694547 |

For this generated dataset, SVR achieved both lower MSE and higher $R^2$.

Important limitation: the dataset currently covers a narrow range of starting angles and uses zero initial angular velocities, so these results should be interpreted as a baseline interpolation experiment rather than a general solution to chaotic motion prediction.

---

## Evaluation plots

### Random Forest: true vs predicted

![Random Forest true vs predicted](results/true_vs_predicted_rfr.png)

### SVR: true vs predicted

![SVR true vs predicted](results/true_vs_predicted_svr.png)

### Metric comparison

![MSE comparison](results/model_mse_comparison.png)

![R2 comparison](results/model_r2_comparison.png)

---

## Technical explanation

Read the full explanation here:

```text
PROJECT_DEEP_DIVE.md
```

It covers:

- the physical assumptions behind the model;
- why angles are used instead of Cartesian coordinates;
- position and velocity derivations;
- kinetic energy and potential energy;
- the Lagrangian derivation;
- the double pendulum acceleration formulae;
- the state-vector form used in code;
- the RK4 integration method;
- line-by-line explanations of the Python files;
- dataset generation;
- Random Forest vs SVR comparison;
- limitations and future improvements.

---

## Status

This is a working portfolio project.

Completed:

- double pendulum equations implemented;
- RK4 simulation implemented;
- interactive animation working;
- slider update bug fixed;
- dataset generation working;
- Random Forest training working;
- SVR training working;
- model comparison script working;
- trained models saved;
- plots generated;
- detailed project explanation included.

Future improvements:

- generate a larger and more varied dataset;
- include nonzero initial angular velocities;
- predict full future trajectories rather than one future angle;
- add energy conservation validation;
- add a trail, pause button, and speed control to the animation;
- add command-line arguments for masses, lengths, angles, and dataset size.

---

## Sources

The mathematical derivation in `PROJECT_DEEP_DIVE.md` is based on the standard ideal planar double pendulum model and was cross-checked against:

- University of Maryland double pendulum notes: <https://physics.umd.edu/hep/drew/pendulum2.html>
- myPhysicsLab double pendulum derivation: <https://www.myphysicslab.com/pendulum/double-pendulum-en.html>
- myPhysicsLab Double Pendulum PDF by Erik Neumann: <https://www.myphysicslab.com/develop/docs/Double_Pendulum.pdf>
- SimFrame double pendulum example: <https://simframe.readthedocs.io/en/latest/example_double_pendulum.html>
