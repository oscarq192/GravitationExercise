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
    rtol=1e-2,
    atol=1e-1
)

# Orbital energy conservation check
x_results, y_results, v_x_results, v_y_results = results.y

speed = np.sqrt(v_x_results ** 2 + v_y_results ** 2)
r = np.sqrt(x_results ** 2 + y_results ** 2)
energy = 0.5 * M_M * speed ** 2 - (G * M_E * M_M) / r
fractional_energy = (energy - energy[0]) / np.abs(energy[0])

# Orbital angular momentum check
L = M_M * (x_results * v_y_results - y_results * v_x_results)
fractional_l = (L - L[0]) / np.abs(L[0])

# Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 12))

ax1.set_aspect("equal")
ax1.set_xlabel("x coordinate of Moon (m)")
ax1.set_ylabel("y coordinate of Moon (m)")
ax1.set_title("Orbit of the Moon around the Earth")
ax1.plot(x_results, y_results, label="Moon")
ax1.plot(0, 0, "ro", label="Earth")
ax1.legend()

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Fractional Change")
ax2.set_title("Energy and Angular Momentum Conservation")
ax2.plot(results.t, fractional_energy, label="Energy", color="orange")
ax2.plot(results.t, fractional_l, label="Angular Momentum", color="purple")
ax2.legend()
ax2.set_box_aspect(1)

plt.show()