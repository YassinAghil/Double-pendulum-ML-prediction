# Double Pendulum Simulation — Project Deep Dive

This document explains the project in enough detail that a reader could reproduce the simulation and machine learning experiment from scratch.

The target reader is assumed to be comfortable with Python and A-level Further Maths, with only basic physics knowledge. The physics is therefore built from mathematical ideas: coordinates, derivatives, energy, and numerical integration.

---

## Table of contents
- [Note](#note)
- [1. Project aim](#1-project-aim)
- [2. Project structure](#2-project-structure)
- [3. Physical assumptions](#3-physical-assumptions)
- [4. Why angles are used](#4-why-angles-are-used)
- [5. Coordinates of the masses](#5-coordinates-of-the-masses)
- [6. Velocity derivation](#6-velocity-derivation)
- [7. Kinetic and potential energy](#7-kinetic-and-potential-energy)
- [8. The Lagrangian](#8-the-lagrangian)
- [9. Euler-Lagrange equations](#9-euler-lagrange-equations)
- [10. Coupled equations of motion](#10-coupled-equations-of-motion)
- [11. Solved acceleration formulae](#11-solved-acceleration-formulae)
- [12. State-vector form](#12-state-vector-form)
- [13. RK4 integration](#13-rk4-integration)
- [14. `simulate.py`](#14-simulatepy)
- [15. `build_dataset.py`](#15-build_datasetpy)
- [16. `train_rfr.py`](#16-train_rfrpy)
- [17. `train_svr.py`](#17-train_svrpy)
- [18. `compare_models.py`](#18-compare_modelspy)
- [19. Model comparison results](#19-model-comparison-results)
- [20. What the plots mean](#20-what-the-plots-mean)
- [21. Current limitations](#21-current-limitations)
- [22. Future improvements](#22-future-improvements)
- [23. Source list](#23-source-list)

---
# Note
I would recommend watching [this](https://youtu.be/Hc8_QO2dZU4?si=S3yCqFqhGrTl_kRG) excellent video by Younes labs which explains the maths behind Double pendulum simulation as well as the code so it should be good starting point for anyone interested in the maths and the code to be explained in parallel.

This document should provide a project overview as well as explain everything in as much detail as possible so anyon can reproduce it on their own. If you encounter mistakes in the documents or code or have any suggestions, please feel free to submit a pull request or contact me.

# 1. Project aim

The project has two connected goals.

First, it simulates an ideal double pendulum using the standard nonlinear equations of motion. The system is integrated numerically using fourth-order Runge-Kutta because there is no simple closed-form expression for the full motion.

Second, it uses the simulator to generate machine learning data. The model sees the early motion of the pendulum and tries to predict a later value of the second angle.

The supervised learning problem is:

$$
[\theta_1(0),\ldots,\theta_1(199),\theta_2(0),\ldots,\theta_2(199)] \rightarrow \theta_2(500)
$$

The default time step is:

$$
h = 0.005
$$

So the first 200 time steps represent:

$$
200 \times 0.005 = 1.0\text{ second}
$$

and time index 500 represents:

$$
500 \times 0.005 = 2.5\text{ seconds}
$$

So the ML task can be described in words as:

> Use the first 1 second of motion to predict $\theta_2$ at 2.5 seconds.

---

# 2. Project structure

The final project structure is:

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

The purpose of each main file is:

| File | Purpose |
|---|---|
| `src/simulate.py` | Simulates and animates the double pendulum |
| `src/build_dataset.py` | Generates `.npz` datasets from simulations |
| `src/train_rfr.py` | Trains a Random Forest regressor |
| `src/train_svr.py` | Trains an SVR model with scaling |
| `src/compare_models.py` | Trains both models on the same split, compares them, saves plots/results |
| `README.md` | Quick GitHub overview |
| `PROJECT_DEEP_DIVE.md` | Full maths and code explanation |

---

# 3. Physical assumptions

The model is the standard ideal planar double pendulum:

- two point masses;
- two rigid massless rods;
- no air resistance;
- no friction at the pivots;
- fixed top pivot;
- motion restricted to a vertical plane;
- gravitational acceleration is constant.

The code uses:

```python
g = 9.81
m1 = 1.0
m2 = 1.0
l1 = 1.0
l2 = 1.0
```

where:

| Symbol | Code variable | Meaning |
|---|---|---|
| $g$ | `g` | gravitational acceleration |
| $m_1$ | `m1` | mass of the first bob |
| $m_2$ | `m2` | mass of the second bob |
| $l_1$ | `l1` | length of the first rod |
| $l_2$ | `l2` | length of the second rod |

---

# 4. Why angles are used

A double pendulum has two masses moving in a plane, so it may seem natural to use Cartesian coordinates:

$$
(x_1,y_1), \quad (x_2,y_2)
$$

However, the rods have fixed length. That means the coordinates must satisfy constraints:

$$
x_1^2+y_1^2=l_1^2
$$

and:

$$
(x_2-x_1)^2+(y_2-y_1)^2=l_2^2
$$

Using Cartesian coordinates would force us to handle these constraints directly.

Angles avoid the constraint problem. The system has only two degrees of freedom:

$$
\theta_1, \theta_2
$$

where:

- $\theta_1$ is the angle of the first rod from the downward vertical;
- $\theta_2$ is the angle of the second rod from the downward vertical.

This automatically preserves the rod lengths.

---

# 5. Coordinates of the masses

With angles measured from the downward vertical, the first mass has position:

$$
x_1=l_1\sin\theta_1
$$

$$
y_1=-l_1\cos\theta_1
$$

The minus sign appears because the downward direction is negative in the usual screen coordinate convention used here.

The second mass is attached to the first mass, so its position is:

$$
x_2=x_1+l_2\sin\theta_2
$$

$$
y_2=y_1-l_2\cos\theta_2
$$

Substituting the first mass coordinates gives:

$$
x_2=l_1\sin\theta_1+l_2\sin\theta_2
$$

$$
y_2=-l_1\cos\theta_1-l_2\cos\theta_2
$$

The code implements this in `angles_to_coords()`:

```python
x1_arr = l1 * np.sin(theta1_arr)
y1_arr = -l1 * np.cos(theta1_arr)

x2_arr = x1_arr + l2 * np.sin(theta2_arr)
y2_arr = y1_arr - l2 * np.cos(theta2_arr)
```

---

# 6. Velocity derivation

Velocity is the time derivative of position.

For the first mass:

$$
x_1=l_1\sin\theta_1
$$

Differentiate with respect to time:

$$
\dot{x}_1=l_1\cos\theta_1\dot{\theta}_1
$$

Using:

$$
\omega_1=\dot{\theta}_1
$$

we get:

$$
\dot{x}_1=l_1\omega_1\cos\theta_1
$$

Similarly:

$$
y_1=-l_1\cos\theta_1
$$

so:

$$
\dot{y}_1=l_1\omega_1\sin\theta_1
$$

The speed squared is:

$$
v_1^2=\dot{x}_1^2+\dot{y}_1^2
$$

Substituting:

$$
v_1^2=l_1^2\omega_1^2\cos^2\theta_1+l_1^2\omega_1^2\sin^2\theta_1
$$

Using:

$$
\sin^2x+\cos^2x=1
$$

we get:

$$
v_1^2=l_1^2\omega_1^2
$$

For the second mass:

$$
x_2=l_1\sin\theta_1+l_2\sin\theta_2
$$

$$
y_2=-l_1\cos\theta_1-l_2\cos\theta_2
$$

Differentiate:

$$
\dot{x}_2=l_1\omega_1\cos\theta_1+l_2\omega_2\cos\theta_2
$$

$$
\dot{y}_2=l_1\omega_1\sin\theta_1+l_2\omega_2\sin\theta_2
$$

Then:

$$
v_2^2=\dot{x}_2^2+\dot{y}_2^2
$$

Expanding and using:

$$
\cos A\cos B+\sin A\sin B=\cos(A-B)
$$

gives:

$$
v_2^2=l_1^2\omega_1^2+l_2^2\omega_2^2+2l_1l_2\omega_1\omega_2\cos(\theta_1-\theta_2)
$$

This cross-term is the first major sign that the two pendulum arms are dynamically coupled.

---

# 7. Kinetic and potential energy

Kinetic energy is:

$$
T=\frac{1}{2}mv^2
$$

So the total kinetic energy is:

$$
T=\frac{1}{2}m_1v_1^2+\frac{1}{2}m_2v_2^2
$$

Substituting the speed expressions:

$$
T=\frac{1}{2}m_1l_1^2\omega_1^2+\frac{1}{2}m_2\left(l_1^2\omega_1^2+l_2^2\omega_2^2+2l_1l_2\omega_1\omega_2\cos(\theta_1-\theta_2)\right)
$$

Therefore:

$$
T=\frac{1}{2}(m_1+m_2)l_1^2\omega_1^2+\frac{1}{2}m_2l_2^2\omega_2^2+m_2l_1l_2\omega_1\omega_2\cos(\theta_1-\theta_2)
$$

Gravitational potential energy is:

$$
V=mgy
$$

Using:

$$
y_1=-l_1\cos\theta_1
$$

$$
y_2=-l_1\cos\theta_1-l_2\cos\theta_2
$$

we get:

$$
V=m_1gy_1+m_2gy_2
$$

so:

$$
V=-(m_1+m_2)gl_1\cos\theta_1-m_2gl_2\cos\theta_2
$$

---

# 8. The Lagrangian

The Lagrangian is:

$$
L=T-V
$$

Let:

$$
M=m_1+m_2
$$

and:

$$
\Delta=\theta_1-\theta_2
$$

Then:

$$
L=\frac{1}{2}Ml_1^2\omega_1^2+\frac{1}{2}m_2l_2^2\omega_2^2+m_2l_1l_2\omega_1\omega_2\cos\Delta+Mgl_1\cos\theta_1+m_2gl_2\cos\theta_2
$$

The Lagrangian is useful because it lets us derive equations of motion while automatically respecting the rod-length constraints.

---

# 9. Euler-Lagrange equations

For a generalized coordinate $q$, the Euler-Lagrange equation is:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right)-\frac{\partial L}{\partial q}=0
$$

For the double pendulum, the generalized coordinates are:

$$
q_1=\theta_1, \quad q_2=\theta_2
$$

and:

$$
\dot{q}_1=\omega_1, \quad \dot{q}_2=\omega_2
$$

So we use:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \omega_1}\right)-\frac{\partial L}{\partial \theta_1}=0
$$

and:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \omega_2}\right)-\frac{\partial L}{\partial \theta_2}=0
$$

---

# 10. Coupled equations of motion

After applying the Euler-Lagrange equations, the coupled equations can be written as:

$$
Ml_1\alpha_1+m_2l_2\alpha_2\cos\Delta=-m_2l_2\omega_2^2\sin\Delta-Mg\sin\theta_1
$$

and:

$$
l_1\alpha_1\cos\Delta+l_2\alpha_2=l_1\omega_1^2\sin\Delta-g\sin\theta_2
$$

where:

$$
\alpha_1=\ddot{\theta}_1, \quad \alpha_2=\ddot{\theta}_2
$$

These equations are coupled because $\alpha_1$ and $\alpha_2$ appear together. The acceleration of one rod depends on the other rod.

---

# 11. Solved acceleration formulae

Solving the coupled equations for $\alpha_1$ and $\alpha_2$ gives the formulae used in code:

$$
\alpha_1=\frac{-g(2m_1+m_2)\sin\theta_1-m_2g\sin(\theta_1-2\theta_2)-2m_2\sin\Delta\left(l_2\omega_2^2+l_1\omega_1^2\cos\Delta\right)}{l_1\left(2m_1+m_2-m_2\cos(2\Delta)\right)}
$$

and:

$$
\alpha_2=\frac{2\sin\Delta\left(l_1\omega_1^2(m_1+m_2)+g(m_1+m_2)\cos\theta_1+l_2m_2\omega_2^2\cos\Delta\right)}{l_2\left(2m_1+m_2-m_2\cos(2\Delta)\right)}
$$

with:

$$
\Delta=\theta_1-\theta_2
$$

The code uses:

```python
delta = theta1 - theta2
```

so the code convention matches the derivation.

---

# 12. State-vector form

The equations are second-order because they involve angular accelerations.

Numerical integrators are usually easier to write for first-order systems. So the project stores:

$$
s=\begin{bmatrix}\theta_1\\\omega_1\\\theta_2\\\omega_2\end{bmatrix}
$$

The derivative of the state is:

$$
\frac{ds}{dt}=\begin{bmatrix}\omega_1\\\alpha_1\\\omega_2\\\alpha_2\end{bmatrix}
$$

In code:

```python
return np.array([dtheta1, alpha1, dtheta2, alpha2], dtype=float)
```

where:

```python
dtheta1 = omega1
dtheta2 = omega2
```

---

# 13. RK4 integration

The simulation uses fourth-order Runge-Kutta.

For a system:

$$
\frac{ds}{dt}=f(s)
$$

RK4 estimates four slopes:

$$
k_1=f(s_n)
$$

$$
k_2=f\left(s_n+\frac{h}{2}k_1\right)
$$

$$
k_3=f\left(s_n+\frac{h}{2}k_2\right)
$$

$$
k_4=f(s_n+hk_3)
$$

Then combines them:

$$
s_{n+1}=s_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4)
$$

In code:

```python
k1 = derivatives(s)
k2 = derivatives(s + h / 2 * k1)
k3 = derivatives(s + h / 2 * k2)
k4 = derivatives(s + h * k3)

s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
```

RK4 is used instead of Euler's method because the double pendulum is nonlinear and sensitive to small numerical errors.

---

# 14. `simulate.py`

`simulate.py` contains the physics and animation.

## 14.1 Imports

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider
```

- `numpy` handles arrays, trigonometry, and radians.
- `matplotlib.pyplot` draws the animation.
- `FuncAnimation` repeatedly calls the update function.
- `Slider` creates interactive initial-angle controls.

## 14.2 Constants

```python
g = 9.81
m1 = 1.0
m2 = 1.0
l1 = 1.0
l2 = 1.0
h = 0.005
T = 10
steps = int(T / h)
```

This defines the physical system and numerical time grid.

## 14.3 `derivatives(state)`

This function receives:

```python
[theta1, omega1, theta2, omega2]
```

and returns:

```python
[omega1, alpha1, omega2, alpha2]
```

The important line is:

```python
delta = theta1 - theta2
```

This relative angle is used in the double pendulum acceleration equations.

The denominator:

```python
denominator = 2 * m1 + m2 - m2 * np.cos(2 * delta)
```

appears in both acceleration formulae.

## 14.4 `run_sim(...)`

`run_sim()` creates the initial state, loops through all time steps, stores the current angles, applies RK4, and returns:

```python
theta1_arr, theta2_arr
```

These arrays store the full angle history of the simulation.

## 14.5 `angles_to_coords(...)`

The physics is done in angle space, but the animation needs coordinates.

This helper converts all angle arrays into coordinate arrays:

```python
x1_arr, y1_arr, x2_arr, y2_arr = angles_to_coords(theta1_arr, theta2_arr)
```

This also fixes the old slider issue because new coordinates are recalculated whenever the sliders generate a new simulation.

## 14.6 `main()`

The animation code is inside `main()` and protected by:

```python
if __name__ == "__main__":
    main()
```

This matters because other scripts import `run_sim()` from `simulate.py`. The animation should only open when `simulate.py` is run directly, not when it is imported.

---

# 15. `build_dataset.py`

`build_dataset.py` uses the simulator to generate supervised learning data.

The important function is:

```python
def build_dataset(...):
```

It accepts:

- output filename;
- minimum and maximum starting angles;
- grid size;
- input window length;
- output prediction index.

The code creates angle grids using:

```python
theta1_vals = np.radians(np.linspace(theta1_min_deg, theta1_max_deg, grid_size))
theta2_vals = np.radians(np.linspace(theta2_min_deg, theta2_max_deg, grid_size))
```

For each pair of starting angles, it runs:

```python
theta1_arr, theta2_arr = run_sim(theta1_init, theta2_init)
```

Then it creates the feature vector:

```python
features = np.concatenate([theta1_arr[:t_in], theta2_arr[:t_in]])
```

and target:

```python
target = theta2_arr[t_out]
```

The medium dataset uses a 15 by 15 grid:

$$
15\times15=225\text{ samples}
$$

Each row has 400 features:

$$
200+200=400
$$

---

# 16. `train_rfr.py`

This script trains the Random Forest baseline.

The main reusable function is:

```python
def train_model_rfr(X_train, y_train, X_test, y_test):
```

It creates:

```python
model = RandomForestRegressor(n_estimators=200, random_state=42)
```

Then:

```python
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

It evaluates using:

```python
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
```

The function returns:

```python
mse, r2, y_pred, model
```

The script is import-safe because training only happens inside:

```python
if __name__ == "__main__":
    main()
```

This allows `compare_models.py` to import `train_model_rfr()` without printing or training automatically.

---

# 17. `train_svr.py`

This script trains the Support Vector Regressor.

SVR needs scaling because it uses distances in feature space. The code therefore uses:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The training data uses `fit_transform` because the scaler must learn the mean and standard deviation from the training data.

The test data uses only `transform` because the test data should not influence preprocessing. This avoids data leakage.

The model is:

```python
model = SVR(kernel="rbf", C=10.0, epsilon=0.01)
```

The returned object is a bundle:

```python
model_bundle = {
    "scaler": scaler,
    "model": model,
}
```

This is important because future predictions must use the same scaler.

---

# 18. `compare_models.py`

This script performs the clean experiment.

It loads the dataset once, then performs one train-test split:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Both models use this same split, which makes the comparison fair.

It then trains both models:

```python
mse_rfr, r2_rfr, y_pred_rfr, model_rfr = train_model_rfr(...)
mse_svr, r2_svr, y_pred_svr, model_bundle_svr = train_model_svr(...)
```

The best model by $R^2$ is chosen using:

```python
best_model_by_r2 = "SVR" if r2_svr > r2_rfr else "Random Forest"
```

The best model by MSE is chosen using:

```python
best_model_by_mse = "SVR" if mse_svr < mse_rfr else "Random Forest"
```

This reflects the metric meanings:

- for MSE, lower is better;
- for $R^2$, higher is better.

The script saves:

- `results/model_comparison.txt`;
- `results/true_vs_predicted_rfr.png`;
- `results/true_vs_predicted_svr.png`;
- `results/model_mse_comparison.png`;
- `results/model_r2_comparison.png`;
- `models/random_forest_model.joblib`;
- `models/svr_model.joblib`.

---

# 19. Model comparison results

Using the medium dataset:

| Model | MSE | $R^2$ |
|---|---:|---:|
| Random Forest | 0.0029136639169759855 | 0.9874776770921122 |
| SVR | 0.00004882865585394663 | 0.9997901445694547 |

SVR performed better on this dataset because it achieved:

- lower MSE;
- higher $R^2$.

This means that, for the current generated dataset and train-test split, the SVR predictions were closer to the true target values.

However, this does not mean SVR has solved general chaotic double pendulum prediction. The dataset is narrow and only tests interpolation inside a limited initial-condition range.

---

# 20. What the plots mean

The true-vs-predicted plots compare:

$$
y = \text{true future }\theta_2
$$

against:

$$
\hat{y}=\text{predicted future }\theta_2
$$

The diagonal line represents perfect prediction:

$$
\hat{y}=y
$$

If the points lie close to this line, the model is predicting well.

The MSE comparison plot shows prediction error. Lower is better.

The $R^2$ comparison plot shows explained variance. Higher is better.

---

# 21. Current limitations

The project is GitHub-ready as a working portfolio project, but it still has meaningful limitations.

## 21.1 Narrow dataset

The default dataset varies:

$$
\theta_1\in[110^\circ,130^\circ]
$$

and:

$$
\theta_2\in[80^\circ,100^\circ]
$$

This is a small region of possible initial conditions.

## 21.2 Zero initial angular velocities

The dataset currently uses:

$$
\omega_1=0, \quad \omega_2=0
$$

for every simulation.

A stronger dataset would vary both angles and angular velocities.

## 21.3 Single future target

The model predicts one future value:

$$
\theta_2[500]
$$

It does not predict the full future trajectory.

## 21.4 No energy validation yet

The simulation should ideally include an energy conservation check. For an ideal frictionless double pendulum, total mechanical energy should stay almost constant, with only small numerical drift.

---

# 22. Future improvements

Good next steps:

1. Add an energy conservation plot.
2. Return full state history, including angular velocities.
3. Generate larger datasets with wider angle ranges.
4. Include nonzero initial angular velocities.
5. Predict multiple future time steps rather than one future angle.
6. Use $\sin\theta$ and $\cos\theta$ features to avoid angle wrap-around issues.
7. Add command-line arguments for dataset size and physical parameters.
8. Add a trail, pause button, and speed slider to the animation.
9. Test more models and tune hyperparameters.
10. Add cross-validation for more reliable model comparison.

---

# 23. Source list

The equations and derivation were cross-checked against standard double pendulum references:

1. University of Maryland, **Double Pendulum**  
   <https://physics.umd.edu/hep/drew/pendulum2.html>

2. myPhysicsLab, **Double Pendulum**  
   <https://www.myphysicslab.com/pendulum/double-pendulum-en.html>

3. Erik Neumann / myPhysicsLab, **Double Pendulum Equations of Motion PDF**  
   <https://www.myphysicslab.com/develop/docs/Double_Pendulum.pdf>

4. SimFrame documentation, **Example: Double Pendulum**  
   <https://simframe.readthedocs.io/en/latest/example_double_pendulum.html>

These sources use the same ideal physical model: point masses, massless rods, fixed pivot, vertical plane, and gravity.
