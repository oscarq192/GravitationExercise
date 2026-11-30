import scipy.integrate as si
import numpy as np
import matplotlib.pyplot as plt

# Constants and global variables
G = 6.6743E-11
M_E = 5.9722E24
M_M = 7.34767309E22

# Initial state
x_m_0 = 3.84748e8
y_m_0 = 0
v_mx_0 = 0
v_modifier = 1
v_my_0 = np.sqrt(G * M_E / x_m_0) * v_modifier
initial_value = (x_m_0, y_m_0, v_mx_0, v_my_0)

# Orbital period
t_min = 0
a = 1.0 / ((2.0 / x_m_0) - (v_my_0 ** 2 / (G * M_E)))
t_max = 2 * np.pi * np.sqrt((a ** 3) / (G * M_E))
t_span = (t_min, t_max)
t_eval = np.linspace(t_min, t_max, 100)

# Derivative function
def earth_moon(t, state: tuple, gravity=G, m_e=M_E) -> tuple:
    x_m, y_m, v_m_x, v_m_y = state

    r_m = np.sqrt(x_m ** 2 + y_m ** 2)

    dx_dt = v_m_x
    dy_dt = v_m_y

    dvx_dt = - (m_e * gravity * x_m) / r_m ** 3
    dvy_dt = - (m_e * gravity * y_m) / r_m ** 3

    return dx_dt, dy_dt, dvx_dt, dvy_dt

# Solver
results = si.solve_ivp(
    fun=earth_moon,
    t_span=t_span,
    y0=initial_value,
    method='RK45',
    t_eval=t_eval,
    args=(G, M_E),
    rtol=1e-8,
    atol=1e-1
)

# Orbital energy conservation check
v_squared = results.y[2] ** 2 + results.y[3] ** 2
r = np.sqrt(results.y[0] ** 2 + results.y[1] ** 2)
energy = 0.5 * M_M * v_squared - (G * M_E * M_M) / r

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

ax1.set_aspect("equal")
ax1.set_xlabel("x coordinate of Moon (m)")
ax1.set_ylabel("y coordinate of Moon (m)")
ax1.set_title("Orbit of the Moon around the Earth")
ax1.plot(results.y[0], results.y[1], label="Moon")
ax1.plot(0, 0, "ro")

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Energy (J)")
ax2.set_title("Energy Conservation")
ax2.plot(results.t, energy, label="Energy", color="orange")

plt.legend()
plt.show()