# PDE Solvers:  Cahn-Hilliard Equations and Poisson Equation
**Numerical Simulations for Phase Separation and Electromagnetism**

Python code to simulate the Cahn-Hilliard equation for phase separation dynamics and the Poisson equation (3D/2D) for electrostatic/magnetic potentials and fields.

## Metadata
- **Author:** Sangwon Kang
- **Date:** 2026-03-26
- **Python Version:** 3.12.11

## Requirements
- numpy
- matplotlib
- numba (for optimised Poisson solvers)
- scipy
- csv

---

## 1. Cahn-Hilliard Equation
This simulation models the process of phase separation in a binary fluid mixture, where the components spontaneously separate into distinct domains to minimise free energy. It employs a numerical solution for the Laplacian operator using the explicit (Euler) algorithm.

### Mathematical Formulation
The dynamics of the order parameter $\phi(\mathbf{x}, t)$ is defined by:
$$\frac{\partial \phi(\mathbf{x}, t)}{\partial t} = M \nabla^2 \mu(\mathbf{x}, t)$$
where the chemical potential $\mu$ is derived from the Ginzburg-Landau free energy functional:
$$\mu(\mathbf{x}, t) = -a \phi(\mathbf{x}, t) (1 - \phi(\mathbf{x}, t)^2) - \kappa \nabla^2 \phi(\mathbf{x}, t)$$

### ch_equation.py
This code simulates the time evolution of the order parameter $\phi$ using the Cahn-Hilliard equation with periodic boundary conditions.

#### Key Functions
- `update_ch`: Updates the concentration field $\phi$ by calculating the chemical potential $\mu$ and its Laplacian. It uses `np.roll` to implement periodic boundary conditions for the Laplacian operator.
- `calculate_free_energy`: Computes the total free energy of the system, which consists of the bulk energy (double-well potential) and the interface energy (gradient term).
- `plot_energy_density`: Runs the simulation for a set number of steps and plots the total free energy over time to verify energy minimization.
- `main`: Initializes the simulation with a random concentration field ($\phi_0 + \text{noise}$) and generates a real-time animation of the phase separation.

#### Parameters
- `N`: Size of the simulation grid (e.g., 100x100).
- `dx`: Spatial step size.
- `dt`: Time step size (chosen to satisfy stability conditions for the explicit method).
- `kappa`: Surface tension parameter related to the interface width.
- `M`: Mobility constant.

#### Command line example
```bash
python ch_equation.py
```

---

## 2. Poisson Equation Solver
This simulation solves the Poisson equation $\nabla^2 \phi = -\rho / \epsilon_0$ (or $\nabla^2 A_z = -\mu_0 J_z$) using the **Gauss-Seidel** method and **Successive Over-Relaxation (SOR)** for faster convergence.

### poisson.py
This code contains 3D and 2D solvers to find the potential and resulting vector fields (Electric/Magnetic fields). It specifically explores the optimal relaxation factor $\omega$ for SOR.

#### Key Functions
- `solve_poisson`: A 3D solver using the Gauss-Seidel method with Dirichlet boundary conditions.
- `compute_E`: Calculator of E = -grad(phi) for dx = 1
- `solve_poisson_2d`: A 2D version optimised for magnetic vector potential $A_z$.
- `solve_magnetic_sor`: Implements the SOR algorithm: $\phi_{new} = \phi_{old} + \omega (\phi_{GS} - \phi_{old})$.
- `plot_potential`: Plots a contour plot of the electric potential strength in space, a vector plot of the electric field  as well as their strenght as a function of the distance with fits.
- `plot_magnet`: Plots a contour plot of the magnetic potential strength in space, a vector plot of the magnetic field  as well as their strenght as a function of the distance with fits.
- `plot_sor_analysis`: Performs a parameter sweep over $\omega$ to find the value of magnetic potential that minimises iterations and plot the results.

#### Command line example
```bash
python poisson.py
```