import scipy.integrate as si
import numpy as np
import matplotlib.pyplot as plt

# Constants
G = 6.6743E-11
M_E = 5.9722E24
R_E = 6378137.0
RHO = M_E /(4 * np.pi * R_E ** 3 / 3)

# Limits
r_p0 = 0
r_p1 = R_E
phi_p0 = 0
phi_p1 = 2 * np.pi
theta_p0 = 0
theta_p1 = np.pi

# Coordinate and results grid
numpoints = 101
r_grid = np.linspace(0, 4 * R_E, numpoints)

potential_grid = np.zeros(numpoints)

# Kernel function
def kernel_potential3d(phi_p, theta_p, r_p, r, rho, gravity):
    x = r
    y, z = 0, 0

    x_p = r_p * np.sin(theta_p) * np.cos(phi_p)
    y_p = r_p * np.sin(theta_p) * np.sin(phi_p)
    z_p = r_p * np.cos(theta_p)

    return (-gravity * rho * r_p ** 2 * np.sin(theta_p) /
            np.sqrt(abs((x - x_p) ** 2 + (y - y_p) ** 2 + (z - z_p) ** 2)))

# Split the results grid into inside and outside sections (performance)
radius_idx = int(np.searchsorted(r_grid, R_E))

# Inside
for j, r in enumerate(r_grid[:radius_idx]):
    potential, potential_error = si.tplquad(
        func=kernel_potential3d,
        a=r_p0,
        b=r_p1,
        gfun=theta_p0,
        hfun=theta_p1,
        qfun=phi_p0,
        rfun=phi_p1,
        args=(r, RHO, G),
        epsabs=0,
        epsrel=1e-3
    )

    potential_grid[j] = potential

# Outside
for i, r in enumerate(r_grid[radius_idx:], start=radius_idx):
    potential, potential_error = si.tplquad(
        func=kernel_potential3d,
        a=r_p0,
        b=r_p1,
        gfun=theta_p0,
        hfun=theta_p1,
        qfun=phi_p0,
        rfun=phi_p1,
        args=(r, RHO, G),
        epsabs=0,
        epsrel=1e-3
    )

    potential_grid[i] = potential

# Acceleration due to gravity
g_grid = -1 * np.gradient(potential_grid, r_grid)

# Analytical model (Gauss' Law)
gauss_g = np.zeros_like(potential_grid)
gauss_potential = np.zeros_like(potential_grid)

gauss_g[radius_idx:] = - (4 * np.pi * RHO * G * R_E ** 3) / (3 * r_grid[radius_idx:] ** 2)
gauss_g[:radius_idx] = - 4 * np.pi * RHO * G * r_grid[:radius_idx] / 3

gauss_potential[radius_idx:] = - (4 * np.pi * RHO * G * R_E ** 3) / (3 * r_grid[radius_idx:])
gauss_potential[:radius_idx] = - 2 * np.pi * RHO * G * (3 * R_E ** 2 - r_grid[:radius_idx] ** 2) / 3

g_relative_error = 100 * np.abs(g_grid - gauss_g) / np.abs(gauss_g)
potential_relative_error = 100 * np.abs(potential_grid - gauss_potential) / np.abs(gauss_potential)

# Acceleration plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

ax1.plot(r_grid[:radius_idx + 1], g_grid[:radius_idx + 1], color="r", label="Inside")
ax1.plot(r_grid[radius_idx:], g_grid[radius_idx:], color="b", label="Outside")

ax1.legend()
ax1.set_title("Gravitational Acceleration")
ax1.set_xlabel("r (m)")
ax1.set_ylabel("Gravitational acceleration (ms^-2)")
ax1.set_box_aspect(1)

# Potential plotting
ax2.plot(r_grid[:radius_idx + 1], potential_grid[:radius_idx + 1], color="r", label="Inside")
ax2.plot(r_grid[radius_idx:], potential_grid[radius_idx:], color="b", label="Outside")

ax2.legend()
ax2.set_title("Gravitational Potential")
ax2.set_xlabel("r (m)")
ax2.set_ylabel("Gravitational potential (J/kg)")
ax2.set_box_aspect(1)

# Error plotting
fig2, ax3 = plt.subplots(figsize=(6, 5))

ax3.plot(r_grid, potential_relative_error, color="g", label="Relative Potential Error")
ax3.plot(r_grid, g_relative_error, color="purple", label="Relative Acceleration Error")
ax3.legend()
ax3.set_title("Relative Error Compared to Gauss' Law")
ax3.set_xlabel("r (m)")
ax3.set_ylabel("Relative Error (%)")
ax3.set_box_aspect(1)

plt.show()
