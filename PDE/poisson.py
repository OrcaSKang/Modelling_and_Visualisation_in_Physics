import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import curve_fit
import csv


@njit
def solve_poisson(N, rho, tolerance=1e-8, max_iter=500000):
    """
    3D Poisson equation solver using Gauss-Seidel method
    Boundary Condition: phi = 0 at edges (Dirichlet)
    """
    phi = np.zeros((N, N, N))
    
    for iteration in range(max_iter):
        phi_old = phi.copy()

        # Gauss-Seidel update (In-place)
        for i in range(1, N-1):
            for j in range(1, N-1):
                for k in range(1, N-1):
                    phi[i, j, k] = (1/6.0) * (
                        phi[i+1, j, k] + phi[i-1, j, k] +
                        phi[i, j+1, k] + phi[i, j-1, k] +
                        phi[i, j, k+1] + phi[i, j, k-1] + rho[i, j, k]
                        )
        
        # (RMS Distance)
        diff = np.sqrt(np.mean((phi - phi_old)**2))
        
        if diff < tolerance:
            break        
    return phi


def compute_E(phi):
    """E = -grad(phi) via centred differences (dx=1)."""
    Ex = np.zeros_like(phi)
    Ey = np.zeros_like(phi)
    Ez = np.zeros_like(phi)
    Ex[1:-1, :,    :   ] = -(phi[2:,  :,    :   ] - phi[:-2, :,    :   ]) / 2
    Ey[:,    1:-1, :   ] = -(phi[:,   2:,   :   ] - phi[:,   :-2,  :   ]) / 2
    Ez[:,    :,    1:-1] = -(phi[:,   :,    2:  ] - phi[:,   :,    :-2 ]) / 2
    return Ex, Ey, Ez


@njit
def solve_poisson_2d(N, Jz, tolerance=1e-6, max_iter=10000):
    """
    2D Poisson equation solver for Az (Magnetic Vector Potential)
    Equation: ∇²Az = -µ0 * Jz
    Boundary Condition: Az = 0 at edges
    """
    Az = np.zeros((N, N))
    
    for iteration in range(max_iter):
        Az_old = Az.copy()
        
        # Gauss-Seidel 2D update
        for i in range(1, N-1):
            for j in range(1, N-1):
                # 2D uses 4 neibourhood (1/4.0)
                Az[i, j] = 0.25 * (
                    Az[i+1, j] + Az[i-1, j] +
                    Az[i, j+1] + Az[i, j-1] + Jz[i, j])
        
        diff = np.sqrt(np.mean((Az - Az_old)**2))
        if diff < tolerance:
            break
            
    return Az


@njit
def solve_magnetic_sor(N, Jz, omega, tolerance=1e-5, max_iter=20000):
    """
    Calculate 2D magnetic vector potential using SOR
    """
    Az = np.zeros((N, N))
    
    for iteration in range(1, max_iter + 1):
        max_diff = 0.0
        
        # update (i, j loop)
        for i in range(1, N - 1):
            for j in range(1, N - 1):
                old_val = Az[i, j]
                
                # Calculate the standard Gauss-Seidel
                phi_gs = 0.25 * (Az[i+1, j] + Az[i-1, j] + 
                                 Az[i, j+1] + Az[i, j-1] + Jz[i, j])
            
                # SOR update: phi_new = (1-w)*phi_old + w*phi_gs
                delta_phi = phi_gs - old_val
                new_val = old_val + omega * delta_phi
                Az[i, j] = new_val

                diff = abs(new_val - old_val)
                if diff > max_diff:
                    max_diff = diff

        if max_diff < tolerance:
            return Az, iteration
            
    return Az, max_iter


def plot_potential():
    N = 100  # System size (NxNxN)
    dx = 1
    rho = np.zeros((N, N, N))

    # a single positive charge at the centre of the box
    rho[N//2, N//2, N//2] = 50.0

    phi = solve_poisson(N, rho, tolerance=1e-5)

    Ex, Ey, Ez = compute_E(phi)

    # 4. Visualisation (on Z-axis)
    mid = N // 2
    x, y = np.meshgrid(np.arange(N), np.arange(N))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Potential - imshow
    cont = ax1.contourf(x, y, phi[:, :, mid], levels=20, cmap='RdBu_r')
    fig.colorbar(cont, ax=ax1, label='Potential (phi)')
    ax1.set_title(f'Potential Slice at z={mid}')

    # 2. Electric Field - quiver
    x_grid, y_grid = np.meshgrid(np.arange(N), np.arange(N))
    ax2.quiver(x_grid[::2, ::2], y_grid[::2, ::2], 
            Ex[::2, ::2, mid].T, Ey[::2, ::2, mid].T, color='black')
    ax2.set_title('Electric Field Vectors')

    plt.tight_layout()
    plt.savefig("plots/electric")
    plt.show()

    all_r = []
    all_phi = []
    all_E = []

    E_mag = np.sqrt(Ex**2 + Ey**2 + Ez**2) 

    for i in range(N):
        for j in range(N):
            for k in range(N):
                r = np.sqrt((i-mid)**2 + (j-mid)**2 + (k-mid)**2) * dx
                if 0.5 < r < (N // 2 - 2) * dx:
                    all_r.append(r)
                    all_phi.append(phi[i, j, k])
                    all_E.append(E_mag[i, j, k])

    r_data = np.array(all_r)
    phi_data = np.array(all_phi)
    E_data = np.array(all_E)

    """mask = (r_data > 3.0) & (r_data < 20.0)
    r_data = r_data[mask]
    phi_data = phi_data[mask]
    E_data = E_data[mask]"""

    def power_model(r, A, n):
        return A * np.power(r, n)

    # Electric potential phi fitting: n should be -1
    popt_phi, _ = curve_fit(power_model, r_data, phi_data, p0=[50, -1.0])
    
    # Electric field E fitting: n should be -2
    popt_E, _ = curve_fit(power_model, r_data, E_data, p0=[50, -2.0])

    fig, (ax_phi, ax_e) = plt.subplots(1, 2, figsize=(15, 6))
    r_test = np.linspace(min(r_data), max(r_data), 100)

    # (Left) Potential Plot
    ax_phi.scatter(r_data, phi_data, s=1, alpha=0.1, color='blue', label='Simulation')
    ax_phi.plot(r_test, power_model(r_test, *popt_phi), 'r-', 
                label=f'Best Fit: $\\phi \\propto r^{{{popt_phi[1]:.2f}}}$')
    ax_phi.set_xlabel("Distance r")
    ax_phi.set_ylabel("Potential $\\phi$")
    ax_phi.set_title(f"Potential Decay (n={popt_phi[1]:.3f})")
    ax_phi.legend()
    ax_phi.grid(True, alpha=0.3)

    # (Right) Electric Field Plot
    ax_e.scatter(r_data, E_data, s=1, alpha=0.1, color='green', label='Simulation')
    ax_e.plot(r_test, power_model(r_test, *popt_E), 'r-', 
              label=f'Best Fit: $E \\propto r^{{{popt_E[1]:.2f}}}$')
    ax_e.set_xlabel("Distance r")
    ax_e.set_ylabel("Field Magnitude $E$")
    ax_e.set_title(f"Field Strength Decay (n={popt_E[1]:.3f})")
    ax_e.legend()
    ax_e.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/electric_fit")
    plt.show()

    with open('electric_slice_z_mid.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'phi', 'Ex', 'Ey', 'Ez'])

        for i in range(N):
            for j in range(N):
                writer.writerow([
                    i, j, 
                    phi[i, j, mid], 
                    Ex[i, j, mid], 
                    Ey[i, j, mid], 
                    Ez[i, j, mid]
                ])

    with open('electric_decay_analysis.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['r', 'phi', 'E_mag'])
        
        # record r_data, phi_data, E_data
        for r, p, e in zip(r_data, phi_data, E_data):
            writer.writerow([r, p, e])


def plot_magnet():
    N = 100
    dx = 1
    Jz = np.zeros((N, N))

    Jz[N//2, N//2] = 10.0 

    Az = solve_poisson_2d(N, Jz)

    # Magnetic field B calculation (B = curl A)
    # Bx = dAz/dy, By = -dAz/dx
    dA_di, dA_dj = np.gradient(Az)
    Bx =  dA_dj
    By = -dA_di

    # Visualisation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Potential Az (contour)
    im = ax1.imshow(Az.T, origin='lower', cmap='viridis', extent=[0, N-1, 0, N-1])
    ax1.set_title("Magnetic Vector Potential $A_z$")
    fig.colorbar(im, ax=ax1)

    # Magnetic field B (vector)
    x_grid, y_grid = np.meshgrid(np.arange(N), np.arange(N))
    skip = 5
    ax2.quiver(x_grid[::skip, ::skip], y_grid[::skip, ::skip], 
            Bx[::skip, ::skip].T, By[::skip, ::skip].T, 
            color='red', pivot='mid')
    ax2.set_title(r"Magnetic Field Vectors $\mathbf{B}$")

    plt.tight_layout()
    plt.savefig("plots/magnetic")
    plt.show()

    r_list = []
    Az_list = []
    B_mag_list = []
    
    B_mag = np.sqrt(Bx**2 + By**2)
    centre = N // 2

    for i in range(N):
        for j in range(N):
            r = np.sqrt((i-centre)**2 + (j-centre)**2) * dx
            if 0.5 < r < (N // 2 - 2) * dx:
                r_list.append(r)
                Az_list.append(Az[i, j])
                B_mag_list.append(B_mag[i, j])

    r_data = np.array(r_list)
    Az_data = np.array(Az_list)
    B_data = np.array(B_mag_list)

    # log model for Az
    def log_model(r, a, b):
        return a * np.log(r) + b

    # power model for B
    def power_model(r, A, n):
        return A * np.power(r, n)

    # Az fitting
    popt_Az, _ = curve_fit(log_model, r_data, Az_data, p0=[1, 10])
    # B fitting (n should be -1)
    popt_B, _ = curve_fit(power_model, r_data, B_data, p0=[1, -1.0])

    fig, (ax_az, ax_b) = plt.subplots(1, 2, figsize=(15, 6))
    r_test = np.linspace(min(r_data), max(r_data), 100)

    # Az Plot
    ax_az.scatter(r_data, Az_data, s=1, alpha=0.1, label='Data')
    ax_az.plot(r_test, log_model(r_test, *popt_Az), 'r-', 
               label=f'Fit: $a \\ln(r) + b$ (a={popt_Az[0]:.2f})')
    ax_az.set_title("Vector Potential $A_z$ vs Distance")
    ax_az.legend()

    # B Plot
    ax_b.scatter(r_data, B_data, s=1, alpha=0.1, label='Data')
    ax_b.plot(r_test, power_model(r_test, *popt_B), 'g-', 
              label=f'Fit: ${popt_B[0]:.2f} r^{{{popt_B[1]:.2f}}}$')
    ax_b.set_title("Magnetic Field Strength $B$ vs Distance")
    ax_b.legend()

    plt.tight_layout()
    plt.savefig("plots/magnetic_fit")
    plt.show()

    with open('magnetic_slice_z_mid.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'Az', 'Bx', 'By'])

        for i in range(N):
            for j in range(N):
                writer.writerow([
                    i, j, 
                    Az[i, j], 
                    Bx[i, j], 
                    By[i, j]
                ])

    with open('magnetic_decay_analysis.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['r', 'phi', 'E_mag'])
        
        # record r_data, Az_data, B_data
        for r, p, e in zip(r_data, Az_data, B_data):
            writer.writerow([r, p, e])


def plot_sor():
    N = 100
    Jz = np.zeros((N, N))
    Jz[N//2, N//2] = 10.0

    omega_range = np.linspace(1.0, 1.99, 100)
    iteration_history = []
    
    for w in omega_range:
        _, iters = solve_magnetic_sor(N, Jz, omega=w, tolerance=1e-5)
        iteration_history.append(iters)

    # calculate the theoretical value
    w_opt_theory = 2 / (1 + np.sin(np.pi / N))

    plt.figure(figsize=(10, 6))

    plt.plot(omega_range, iteration_history, 'bo-', markersize=4, label='Measured Iterations')
    
    # theoretical value
    plt.axvline(x=w_opt_theory, color='red', linestyle='--', 
                label=f'Theoretical $\\omega_{{opt}}$ ({w_opt_theory:.3f})')

    plt.yscale('log')
    plt.title(fr"SOR Convergence Rate vs $\omega$ (Grid: {N}x{N})", fontsize=14)
    plt.xlabel(r"Over-relaxation factor $\omega$", fontsize=12)
    plt.ylabel("Number of Iterations to Converge (log scale)", fontsize=12)
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    
    min_iters = min(iteration_history)
    best_w = omega_range[np.argmin(iteration_history)]
    plt.annotate(f'Best $\\omega \\approx$ {best_w:.3f}\n({min_iters} iters)', 
             xy=(best_w, min_iters), 
             xytext=(best_w - 0.4, min_iters * 2), 
             arrowprops=dict(facecolor='black', shrink=0.05),
             fontsize=10)

    plt.tight_layout()
    plt.savefig("plots/sor")
    plt.show()

    with open('magnetic_SOR.csv', 'w', newline='') as f:
        writer = csv.writer(f) 
        writer.writerow(['omega', 'iteration'])
        
        # record omega and iteration
        for w, h, in zip(omega_range, iteration_history):
            writer.writerow([w, h])


if __name__ == "__main__":
    plot_potential()
    
    plot_magnet()

    plot_sor()