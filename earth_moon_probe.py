import scipy.integrate as si
import numpy as np
import matplotlib.pyplot as plt

# Constants and global variables
G = 6.6743E-11
M_E = 5.9722E24
M_M = 7.34767309E22
M_P = 1000 # Mass of the probe

R_M = 1737400
height = 50000

# Initial state
x_m_0 = 384748000
y_m_0 = 0
v_mx_0 = 0
v_my_0 = np.sqrt(G * M_E / x_m_0)

x_p_0 = x_m_0 + R_M + height
y_p_0 = 0
v_px_0 = 0
v_py_0 = v_my_0 + np.sqrt(G * M_M / (R_M + height))

initial_value = (x_m_0, y_m_0, v_mx_0, v_my_0, x_p_0, y_p_0, v_px_0, v_py_0)

# Orbital period
t_min = 0
a = 1.0 / ((2.0 / x_m_0) - (v_my_0 ** 2 / (G * M_E)))
t_max = 2 * np.pi * np.sqrt((a ** 3) / (G * M_E)) * 1.2 / 50
t_span = (t_min, t_max)
t_eval = np.linspace(t_min, t_max, 100)

# Derivative function
def earth_moon_probe(t, state: tuple, gravity=G, m_e=M_E, m_m=M_M) -> tuple:
    x_m, y_m, v_m_x, v_m_y, x_p, y_p, v_p_x, v_p_y = state

    r_m = np.sqrt(x_m ** 2 + y_m ** 2)
    r_p = np.sqrt(x_p ** 2 + y_p ** 2)

    x_pm = x_p - x_m
    y_pm = y_p - y_m
    r_pm = np.sqrt(x_pm ** 2 + y_pm ** 2)

    dxdt_m = v_m_x
    dydt_m = v_m_y

    dvxdt_m = - (m_e * gravity * x_m) / r_m ** 3
    dvydt_m = - (m_e * gravity * y_m) / r_m ** 3

    dxdt_p = v_p_x
    dydt_p = v_p_y

    dvxdt_p = - (m_e * gravity * x_p) / r_p ** 3 - (m_m * gravity * x_pm) / r_pm ** 3
    dvydt_p = - (m_e * gravity * y_p) / r_p ** 3 - (m_m * gravity * y_pm) / r_pm ** 3

    return dxdt_m, dydt_m, dvxdt_m, dvydt_m, dxdt_p, dydt_p, dvxdt_p, dvydt_p

# Solver
results = si.solve_ivp(
    fun=earth_moon_probe,
    t_span=t_span,
    y0=initial_value,
    method='RK45',
    t_eval=t_eval,
    args=(G, M_E, M_M),
    rtol=1e-10,
    atol=1e-10
)

# Orbital energy conservation check
x_m_results, y_m_results, v_xm_results, v_ym_results, x_p_results, y_p_results, v_xp_results, v_yp_results= results.y

speed_m = np.sqrt(v_xm_results ** 2 + v_ym_results ** 2)
speed_p = np.sqrt(v_xp_results ** 2 + v_yp_results ** 2)

r_moon = np.sqrt(x_m_results ** 2 + y_m_results ** 2)
r_probe = np.sqrt(x_p_results ** 2 + y_p_results ** 2)
r_probe_moon = np.sqrt((x_p_results - x_m_results) ** 2 + (y_p_results - y_m_results) ** 2)

moon_energy = 0.5 * M_M * speed_m ** 2 - (G * M_E * M_M) / r_moon
probe_energy = 0.5 * M_P * speed_p ** 2 - (G * M_E * M_P) / r_probe - (G * M_M * M_P) / r_probe_moon

L_moon = M_M * (x_m_results * v_ym_results - y_m_results * v_xm_results)
L_probe = M_P * (x_p_results * v_yp_results - y_p_results * v_xp_results)

total_energy = moon_energy + probe_energy
total_L = L_moon + L_probe
fractional_energy = (total_energy - total_energy[0]) / np.abs(total_energy[0])
fractional_L = (total_L - total_L[0]) / np.abs(total_L[0])

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.set_aspect("equal")

ax1.set_xlabel("x (m))")
ax1.set_ylabel("y (m))")
ax1.set_title("Orbit of the Moon and a satellite around the Earth")
ax1.plot(results.y[0], results.y[1], label="Moon")
ax1.plot(results.y[4], results.y[5], label=" Satellite")
ax1.set_aspect("equal")
ax1.set_box_aspect(1)

ax2.plot(results.t, fractional_energy, label="Energy", color="orange")
ax2.plot(results.t, fractional_L, label="Angular momentum", color="purple")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Fractional Change")
ax2.set_title("Energy and Angular Momentum Conservation")

plt.legend()
plt.show()
