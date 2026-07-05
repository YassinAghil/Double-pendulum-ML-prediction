import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

g = 9.81

m1 = 1.0  # mass 1
m2 = 1.0  # mass 2

l1 = 1.0
l2 = 1.0  # length of rod 1 and 2

omega1 = 0.0
omega2 = 0.0

theta1 = np.radians(120)
theta2 = np.radians(90)

h = 0.005  # time step in seconds
T = 10  # total simulation time in seconds
steps = int(T / h)

state = np.array(
    [theta1, omega1, theta2, omega2], dtype=float
)  # this is the state vector


def derivatives(state):  # Refrence "" for further info
    # takes in the state vector to compute the derivatives
    theta1, omega1, theta2, omega2 = state
    # the derivatives of dtheta_i/dt = omega_i
    dtheta1 = omega1
    dtheta2 = omega2
    # define delta because its used in the equation
    delta = theta1 - theta2
    # since the denomenator is the same for both equations we define it seperatly
    denomenator = 2 * m1 + m2 - m2 * np.cos(2 * delta)
    # compute alpha1
    alpha1 = (
        -g * (2 * m1 + m2) * np.sin(theta1)
        - m2 * g * np.sin(theta1 - 2 * theta2)
        - 2
        * np.sin(delta)
        * m2
        * (l2 * pow(dtheta2, 2) + l1 * pow(dtheta1, 2) * np.cos(delta))
    ) / (l1 * denomenator)
    # compute alpha2
    alpha2 = (
        2
        * np.sin(delta)
        * (
            l1 * pow(dtheta1, 2) * (m1 + m2)
            + g * (m1 + m2) * np.cos(theta1)
            + pow(dtheta2, 2) * l2 * m2 * np.cos(delta)
        )
    ) / (l2 * denomenator)
    # returns the new state vector
    return np.array([dtheta1, alpha1, dtheta2, alpha2])


theta1_init = np.radians(120)
theta2_init = np.radians(90)


def run_sim(theta1_init, theta2_init):
    # omega1 and omega2 are set as 0 to begin with
    state = np.array([theta1_init, 0.0, theta2_init, 0.0])
    # creates an array filled with zeros and its size is "steps"
    theta1_arr = np.zeros(steps)
    theta2_arr = np.zeros(steps)

    s = state.copy()
    for i in range(steps):
        # fills everyposition in the arry with the the new state vector for that timestep
        theta1_arr[i] = s[0]
        theta2_arr[i] = s[2]
        # Runge-Kutta numerical integration method, Refrence "" for further info
        k1 = derivatives(s)
        k2 = derivatives(s + h / 2 * k1)
        k3 = derivatives(s + h / 2 * k2)
        k4 = derivatives(s + h * k3)

        s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return theta1_arr, theta2_arr


def angles_2_coords(theta1_arr, theta2_arr):
    # converts agle arry to x/y arry for the animations
    x1_arr = l1 * np.sin(theta1_arr)
    y1_arr = -l1 * np.cos(theta1_arr)

    x2_arr = x1_arr + l2 * np.sin(theta2_arr)
    y2_arr = y1_arr - l2 * np.cos(theta2_arr)

    return x1_arr, y1_arr, x2_arr, y2_arr


if __name__ == "__main__":
    # Precomputes x, y coordinates for all timesteps
    # converts polar to x, y coordinates

    theta1_arr, theta2_arr = run_sim(theta1_init, theta2_init)
    x1_arr, y1_arr, x2_arr, y2_arr = angles_2_coords(theta1_arr, theta2_arr)
    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.25)

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 1.0)
    ax.set_aspect("equal")

    (line1,) = ax.plot([], [], lw=2, c="blue")
    (line2,) = ax.plot([], [], lw=2, c="red")

    (bob1,) = ax.plot([0], [0], "o", c="blue", markersize=12)
    (bob2,) = ax.plot([0], [0], "o", c="red", markersize=12)

    ax_theta1 = plt.axes([0.15, 0.1, 0.65, 0.03])
    ax_theta2 = plt.axes([0.15, 0.05, 0.65, 0.03])

    slider_theta1 = Slider(ax_theta1, "Theta1", 0, 360, valinit=np.degrees(theta1_init))
    slider_theta2 = Slider(ax_theta2, "Theta2", 0, 360, valinit=np.degrees(theta2_init))

    def update(frame):
        line1.set_data([0, x1_arr[frame]], [0, y1_arr[frame]])
        line2.set_data([x1_arr[frame], x2_arr[frame]], [y1_arr[frame], y2_arr[frame]])
        bob1.set_data([x1_arr[frame]], [y1_arr[frame]])
        bob2.set_data([x2_arr[frame]], [y2_arr[frame]])
        return line1, line2, bob1, bob2

    def slider_update(val):
        global theta1_arr, theta2_arr, x1_arr, y1_arr, x2_arr, y2_arr
        t1 = np.radians(slider_theta1.val)
        t2 = np.radians(slider_theta2.val)
        theta1_arr, theta2_arr = run_sim(t1, t2)
        x1_arr, y1_arr, x2_arr, y2_arr = angles_2_coords(theta1_arr, theta2_arr)

    ani = FuncAnimation(
        fig, update, frames=range(0, steps, 5), interval=h * 1000 * 5, blit=True
    )

    slider_theta1.on_changed(slider_update)
    slider_theta2.on_changed(slider_update)

    plt.show()
