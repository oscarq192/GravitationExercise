import scipy.integrate as si
import numpy as np
import matplotlib.pyplot as plt
import time

# Constants
G = 6.6743E-11
M_E = 5.9722E24

# Boundaries of plate/circle and choice of shape
shape = input("plate/circle (p/c, use plate for vectorised): ")

R = 5E6

x_p0 = -R
x_p1 = R

if shape == "p":
    y_p0func = x_p0
    y_p1func = x_p1
    SIGMA = M_E / ((x_p1 - x_p0) * (y_p1func - y_p0func))

else:
    y_p0func = lambda x: -np.sqrt(R ** 2 - x ** 2)
    y_p1func = lambda x: np.sqrt(R ** 2 - x ** 2)
    SIGMA = M_E / (np.pi * R ** 2)

# Method and observation grid resolution choice
method = input("loop/vectorise (l/v): ")
numpoints = int(input("Number of points (use fewer for loop method): "))

# Potential and g results array initialisation
phi_results = np.zeros((numpoints, numpoints))
gx_results = np.zeros((numpoints, numpoints))
gy_results = np.zeros((numpoints, numpoints))

# Observation grid coordinates
scale = int(input("Observation scale radius: "))

obs_0 = -scale * R
obs_1 = scale * R

obs_x = np.linspace(obs_0, obs_1, numpoints)
obs_y = np.linspace(obs_0, obs_1, numpoints)
obs_z = 1e4

obs_x_grid, obs_y_grid = np.meshgrid(obs_x, obs_y)

# Plate numerical coordinate arrays
plate_x = np.linspace(x_p0, x_p1, numpoints)
plate_y = np.linspace(-R, R, numpoints)

plate_x_grid, plate_y_grid = np.meshgrid(plate_x, plate_y)


# Kernel functions
def kernel_potential(y_p, x_p, y, x, sigma, gravity, z):
    return -sigma * gravity / np.sqrt((x - x_p) ** 2 + (y - y_p) ** 2 + z ** 2)

def kernel_gx(y_p, x_p, y, x, sigma, gravity, z):
    return -sigma * gravity * (x - x_p) / np.sqrt((x - x_p) ** 2 + (y - y_p) ** 2 + z ** 2) ** 3

def kernel_gy(y_p, x_p, y, x, sigma, gravity, z):
    return -sigma * gravity * (y - y_p) / np.sqrt((x - x_p) ** 2 + (y - y_p) ** 2 + z ** 2) ** 3

start_time = time.perf_counter()

# Nested loop method
if method == "l":
    for i in range(phi_results.shape[0]):
        for j in range(phi_results.shape[1]):
            y_r = obs_y[i]
            x_r = obs_x[j]

            # Solvers
            potential, pot_error = si.dblquad(
                func=kernel_potential,
                a=x_p0,
                b=x_p1,
                gfun=y_p0func,
                hfun=y_p1func,
                args=(y_r, x_r, SIGMA, G, obs_z),
                epsabs=1E-4,
                epsrel=1E-4
            )

            gx, gx_error = si.dblquad(
                func=kernel_gx,
                a=x_p0,
                b=x_p1,
                gfun=y_p0func,
                hfun=y_p1func,
                args=(y_r, x_r, SIGMA, G, obs_z),
                epsabs=1E-4,
                epsrel=1E-4
            )

            gy, gy_error = si.dblquad(
                func=kernel_gy,
                a=x_p0,
                b=x_p1,
                gfun=y_p0func,
                hfun=y_p1func,
                args=(y_r, x_r, SIGMA, G, obs_z),
                epsabs=1E-4,
                epsrel=1E-4
            )

            # Store results in results arrays
            phi_results[i, j] = potential
            gx_results[i, j] = gx
            gy_results[i, j] = gy

# Vectorised method
else:
    if shape == "p":
        for i in range(phi_results.shape[0]):
            for j in range(phi_results.shape[1]):
                y_r = obs_y[i]
                x_r = obs_x[j]

                # Calculate kernels
                potential_integrand = kernel_potential(plate_y_grid, plate_x_grid, y_r, x_r, SIGMA, G, obs_z)
                gx_integrand = kernel_gx(plate_y_grid, plate_x_grid, y_r, x_r, SIGMA, G, obs_z)
                gy_integrand = kernel_gy(plate_y_grid, plate_x_grid, y_r, x_r, SIGMA, G, obs_z)

                # Solvers
                potential = np.trapezoid(
                    np.trapezoid(potential_integrand, x=plate_x, axis=1),
                    x=plate_y
                )

                gx = np.trapezoid(
                    np.trapezoid(gx_integrand, x=plate_x, axis=1),
                    x=plate_y
                )

                gy = np.trapezoid(
                    np.trapezoid(gy_integrand, x=plate_x, axis=1),
                    x=plate_y
                )

                # Store results in results arrays
                phi_results[i, j] = potential
                gx_results[i, j] = gx
                gy_results[i, j] = gy

    else:
        raise ValueError("Vectorised method cannot resolve centre of circle.")

# Analytical point mass potential
phi_point = -G * M_E / np.sqrt(obs_x_grid**2 + obs_y_grid**2 + obs_z**2)
percentage_error = (np.abs((phi_results - phi_point) / phi_point) * 100)

# Potential plotting
plt.contourf(obs_x_grid,
             obs_y_grid,
             phi_results,
             levels=150,
             cmap="viridis")
plt.colorbar(label="Gravitational potential (J/kg)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Gravitational Potential")

# Acceleration plotting
plt.quiver(obs_x_grid,
           obs_y_grid,
           gx_results,
           gy_results,
           color="w")

# Point mass difference plotting
plt.figure()

plt.contourf(
    obs_x_grid,
    obs_y_grid,
    percentage_error,
    levels=np.arange(0, 101, 2),
    cmap="plasma",
)

plt.colorbar(label="Percentage error (%)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Percentage Difference from Point Mass Potential")

print("Time taken: {}".format(time.perf_counter() - start_time))
plt.show()

