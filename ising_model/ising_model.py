import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import argparse
from numba import njit
import pandas as pd


@njit
def get_local_energy(matrix, i, j, n, m):
    """Calculate the local energy"""
    s = matrix[i, j]
    neighbours = (matrix[(i-1)%n, j] + matrix[(i+1)%n, j] + 
                 matrix[i, (j-1)%m] + matrix[i, (j+1)%m])
    return -s * neighbours


def run_glauber(n, m, T, total_steps, save_interval):
    """Compute the calculation for the glauber dynamics animation"""
    matrix = np.random.choice([-1, 1], size=(n, m))

    for step in range(total_steps):
        i, j = np.random.randint(0, n), np.random.randint(0, m)

        # Calculate the local neighbour sum
        neighbor_sum = (matrix[(i-1)%n, j] + matrix[(i+1)%n, j] + 
                        matrix[i, (j-1)%m] + matrix[i, (j+1)%m])
        
        delta_E = 2 * matrix[i, j] * neighbor_sum

        if delta_E <= 0 or np.random.rand() < np.exp(-delta_E / T):
            matrix[i, j] *= -1

        if step % save_interval == 0:
            yield matrix.copy() 


def run_kawasaki(n, m, T, total_steps, save_interval):
    """Compute the calculation for the kawasaki dynamics animation"""
    matrix = np.random.choice([-1, 1], size=(n, m))

    for step in range(total_steps):
        idx1, idx2 = np.random.choice(n * m, size=2, replace=False)

        i1, j1 = divmod(idx1, m)
        i2, j2 = divmod(idx2, m)

        # Only run when the selected spins are different
        if matrix[i1, j1] != matrix[i2, j2]:
            is_neighbor = (abs(i1-i2) + abs(j1-j2) == 1) or \
                          (abs(i1-i2) == n-1 and j1 == j2) or \
                          (abs(j1-j2) == m-1 and i1 == i2)
            
            e_before = get_local_energy(matrix, i1, j1, n, m) + get_local_energy(matrix, i2, j2, n, m)

            # Correct the double counting when they are neighbour
            if is_neighbor:
                e_before -= 2 * (-matrix[i1, j1] * matrix[i2, j2])
            
            matrix[i1, j1], matrix[i2, j2] = matrix[i2, j2], matrix[i1, j1]
            
            e_after = get_local_energy(matrix, i1, j1, n, m) + get_local_energy(matrix, i2, j2, n, m)

            if is_neighbor:
                e_after -= 2 * (-matrix[i1, j1] * matrix[i2, j2])
            
            delta_E = e_after - e_before

            if delta_E > 0 and np.random.rand() >= np.exp(-delta_E / T):
                matrix[i1, j1], matrix[i2, j2] = matrix[i2, j2], matrix[i1, j1]

        if step % save_interval == 0:
            yield matrix.copy()


@njit
def jackknife(L, T, C_true, total_energy):
    """Calculate the uncertainty by using jackknife method"""
    n = len(total_energy)
    jackknife_means = np.zeros(n)

    for i in range(n):
        resample = np.delete(total_energy, i)
        C = 1 / (T ** 2) * (np.mean(resample**2) - np.mean(resample)**2)
        jackknife_means[i] = C

    error = np.sqrt(np.sum((jackknife_means - C_true)**2))
    return error


@njit
def glauber_sweep(matrix, T):
    """Execute the Glauber dymamics sweep"""
    n, m = matrix.shape
    for _ in range(n * m):
        i = np.random.randint(0, n)
        j = np.random.randint(0, m)

        s = matrix[i, j]
        neighbor_sum = (
            matrix[(i-1)%n, j] + matrix[(i+1)%n, j] +
            matrix[i, (j-1)%m] + matrix[i, (j+1)%m]
        )

        delta_E = 2 * s * neighbor_sum

        if delta_E <= 0 or np.random.rand() < np.exp(-delta_E / T):
            matrix[i, j] *= -1


@njit
def magnetisation(matrix):
    """Calculate the magnetisation of the system"""
    return np.sum(matrix)


@njit
def measure_observables(L, T, matrix, n_eq=100, n_meas=1000, sweep_between=10):
    """Measure the magnetisation per spin and susceptibility of the system"""
    # Burn in step (for the equilibrium)
    for _ in range(n_eq):
        glauber_sweep(matrix, T)

    M_vals = []

    for _ in range(n_meas):
        for _ in range(sweep_between):
            # Do sweep between each measurement
            glauber_sweep(matrix, T)

        M = magnetisation(matrix)
        M_vals.append(M)

    M_vals = np.array(M_vals)

    M_mean = np.mean(np.abs(M_vals))
    M2_mean = np.mean(M_vals**2)

    N = L * L
    # calculate the susceptibility
    chi = (M2_mean - np.mean(M_vals)**2) / (N * T)

    return M_mean, chi, matrix
 

def plot_magnetisation_and_susceptibility(size, start, end, interval):
    """Plot the magnetisation and susceptibility using measure_observables function"""
    L = size
    temperatures = np.arange(start, end, interval)

    mag_list = []
    chi_list = []

    # This is the initial state (the equilibrium state when T=1)
    chosen_number = np.random.choice([-1, 1])

    matrix = np.full((50, 50), chosen_number)

    for T in temperatures:
        print(f"Running T = {T:.2f}")
        m, chi, matrix = measure_observables(L, T, matrix)
        mag_list.append(m)
        chi_list.append(chi)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(temperatures, mag_list, 'o-', color='blue')
    ax[0].set_xlabel("kB T")
    ax[0].set_ylabel("⟨|M|⟩")
    ax[0].set_title("Magnetisation vs Temperature")
    ax[0].grid(True)

    ax[1].plot(temperatures, chi_list, 'o-', color='red')
    ax[1].set_xlabel("kB T")
    ax[1].set_ylabel("Susceptibility χ")
    ax[1].set_title("Susceptibility vs Temperature")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig("/Users/sangwonkang/Documents/plot1.png", dpi=600)
    plt.show()

    return temperatures, mag_list, chi_list
        

@njit
def get_total_energy(matrix):
    """Compute the total energy of the system"""
    n, m = matrix.shape
    total_e = 0
    for i in range(n):
        for j in range(m):
            s = matrix[i, j]
            neighbours = matrix[(i+1)%n, j] + matrix[i, (j+1)%m]
            total_e += -s * neighbours
    return total_e


@njit
def get_heat_capacity(matrix, size, T, n_eq=100, n_meas=1000, sweep_between=10):
    """Calculate the heat capacity"""
    for _ in range(n_eq):
        glauber_sweep(matrix, T)

    total_energy = []

    for _ in range(n_meas):
        for _ in range(sweep_between):
            glauber_sweep(matrix, T)

        total_energy.append(get_total_energy(matrix))
            
    total_energy = np.array(total_energy)

    E_mean = np.mean(total_energy)
    E2_mean = np.mean(total_energy**2)

    C = 1 / (T ** 2) * (E2_mean - E_mean**2)

    # Calculate the error using jackknife method and the function
    error = jackknife(size, T, C, total_energy)

    return matrix, E_mean, C, error


def plot_heat_capacity(size, start, end, interval):
    """Plot the average energy and heat capacity with uncertainties"""
    # Initial state when T=1 (Equilibrium state)
    chosen_number = np.random.choice([-1, 1])

    matrix = np.full((size, size), chosen_number)
    temperatures = np.arange(start, end, interval)

    E_mean_vals = []
    heat_capacity_vals = []
    heat_capacity_errors= []

    for T in temperatures:
        print(f"Running T = {T:.2f}")
        matrix, E_mean, heat_capacity, error = get_heat_capacity(matrix, size, T) 
        E_mean_vals.append(E_mean)
        heat_capacity_vals.append(heat_capacity)
        heat_capacity_errors.append(error)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(temperatures, E_mean_vals, 'o-', color='blue')
    ax[0].set_xlabel("kB T")
    ax[0].set_ylabel("Average Energy <E>")
    ax[0].set_title("Average Energy vs Temperature")
    ax[0].grid(True)

    ax[1].errorbar(temperatures, heat_capacity_vals, yerr=heat_capacity_errors , fmt='o-', color='red')
    ax[1].set_xlabel("kB T")
    ax[1].set_ylabel("Heat Capacity")
    ax[1].set_title("Heat Capacity vs Temperature")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig("/Users/sangwonkang/Documents/plot2.png", dpi=600)
    plt.show()

    return E_mean_vals, heat_capacity_vals, heat_capacity_errors


@njit
def kawasaki_sweep(matrix, T):
    """Execute kawasaki dynamics sweep"""
    n, m = matrix.shape

    for _ in range(n*m):
        i1, i2 = np.random.randint(0, n), np.random.randint(0, n)
        j1, j2 = np.random.randint(0, m), np.random.randint(0, m)

        # Run only when the spins are different
        if matrix[i1, j1] != matrix[i2, j2]:
            is_neighbor = (abs(i1-i2) + abs(j1-j2) == 1) or \
                          (abs(i1-i2) == n-1 and j1 == j2) or \
                          (abs(j1-j2) == m-1 and i1 == i2)
            
            e_before = get_local_energy(matrix, i1, j1, n, m) + get_local_energy(matrix, i2, j2, n, m)

            # No double counting when they are neighbour
            if is_neighbor:
                e_before -= -2 * (matrix[i1, j1] * matrix[i2, j2])
            
            matrix[i1, j1], matrix[i2, j2] = matrix[i2, j2], matrix[i1, j1]
            
            e_after = get_local_energy(matrix, i1, j1, n, m) + get_local_energy(matrix, i2, j2, n, m)

            if is_neighbor:
                e_after -= -2 * (matrix[i1, j1] * matrix[i2, j2])
            
            delta_E = e_after - e_before

            # Whether to accept the swap
            if delta_E > 0 and np.random.rand() >= np.exp(-delta_E / T):
                matrix[i1, j1], matrix[i2, j2] = matrix[i2, j2], matrix[i1, j1]


@njit
def get_heat_capacity_kawasaki(matrix, size, T, n_eq=1000, n_meas=1000, sweep_between=10):
    """Calculate the heat capacity in Kawasaki dynamics"""
    # Initial burn in (To reach the equilibrium state)
    for _ in range(n_eq):
        kawasaki_sweep(matrix, T)

    total_energy = []

    for _ in range(n_meas):
        for _ in range(sweep_between):
            # Sweep between each measurement
            kawasaki_sweep(matrix, T)

        total_energy.append(get_total_energy(matrix))
            
    total_energy = np.array(total_energy)

    E_mean = np.mean(total_energy)
    E2_mean = np.mean(total_energy**2)

    C = 1 / (T ** 2) * (E2_mean - E_mean**2)

    # Compute the error using jackknife method
    error = jackknife(size, T, C, total_energy)

    return matrix, E_mean, C, error


def plot_heat_capacity_for_kawasaki(size, start, end, interval):
    """Plot the average energy and heat capacity in Kawasaki dynamics"""
    matrix = np.random.choice(np.array([-1, 1]), size=(size, size))
    temperatures = np.arange(start, end, interval)

    E_mean_vals = []
    heat_capacity_vals = []
    error_vals = []

    first_T = temperatures[0]
    for _ in range(5000): 
        kawasaki_sweep(matrix, first_T)

    for T in temperatures:
        print(f"Running T = {T:.2f}")
        matrix, E_mean, heat_capacity, error = get_heat_capacity_kawasaki(matrix, size, T) 
        E_mean_vals.append(E_mean)
        heat_capacity_vals.append(heat_capacity)
        error_vals.append(error)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(temperatures, E_mean_vals, 'o-', color='blue')
    ax[0].set_xlabel("kB T")
    ax[0].set_ylabel("Average Energy <E>")
    ax[0].set_title("Average Energy vs Temperature for Kawasaki")
    ax[0].grid(True)

    ax[1].errorbar(temperatures, heat_capacity_vals, yerr=error_vals, fmt='o-', color='red')
    ax[1].set_xlabel("kB T")
    ax[1].set_ylabel("Heat Capacity")
    ax[1].set_title("Heat Capacity vs Temperature for Kawasaki")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig("/Users/sangwonkang/Documents/plot3.png", dpi=600)
    plt.show()

    return E_mean_vals, heat_capacity_vals, error_vals


def main():
    """The main function, it executes all functions above""" 
    # Add arguments to run this code in the terminal
    parser = argparse.ArgumentParser(description="Ising Model Simulation")

    parser.add_argument('-type', type=str, choices=['glauber', 'kawasaki'], default='glauber', help='Dynamics type')
    parser.add_argument('-size', type=int, default=50, help='Lattice size (N x N)')
    parser.add_argument('-temp', type=float, default=1.0, help='Thermal energy (T)')
    parser.add_argument('-steps', type=int, default=99999999, help='Total simulation steps')
    parser.add_argument('-ani', type=int, default=1, help='Run the animation')
    parser.add_argument('-ms', type=int, default=0, help='Plot magnetisation and Susceptibility')
    parser.add_argument('-ec', type=int, default=0, help='Plot average energy and haat capacity')
    parser.add_argument('-kec', type=int, default=0, help='Plot average energy and haat capacity for Kawasaki dynamics')

    args = parser.parse_args()

    # The number of step (flip) to update the animation frame
    save_interval = 2500

    if args.type == 'glauber':
        frames = run_glauber(args.size, args.size, args.temp, args.steps, save_interval)
    else:
        frames = run_kawasaki(args.size, args.size, args.temp, args.steps, save_interval)

    if args.ani == 1:
        fig, ax = plt.subplots(figsize=(6, 6))
        img = ax.imshow(np.zeros((args.size, args.size)), cmap='binary', vmin=-1, vmax=1, animated=True)
        ax.set_title(f"{args.type.capitalize()} Dynamics (T={args.temp})")

        def update(frame_data):
            img.set_data(frame_data)
            return [img]

        ani = animation.FuncAnimation(fig, update, frames=frames, interval=20, blit=True, cache_frame_data=False)
        plt.tight_layout()
        plt.show()

    temperature = magnet = suscept = None
    mean_glauber = c_glauber = cerror_glauber = None
    mean_kawasaki = c_kasawaki = cerror_kawasaki = None

    if args.ms == 1:
        temperature, magnet, suscept = plot_magnetisation_and_susceptibility(args.size, 1.0, 3.1, 0.1)

    if args.ec == 1:
        mean_glauber, c_glauber, cerror_glauber = plot_heat_capacity(args.size, 1.0, 3.1, 0.1)

    if args.kec ==1:
        mean_kawasaki, c_kasawaki, cerror_kawasaki = plot_heat_capacity_for_kawasaki(args.size, 1.0, 3.1, 0.1)

    # If ms, ec and kec are all 1 (True), save the data points
    if all([args.ms, args.ec, args.kec]):
        data = {
            'Temperature' : temperature,
            'Magnetisation' : magnet,
            'Susceptibility' : suscept,
            'Mean_Energy_Glauber' : mean_glauber,
            'Heat_Capacity' : c_glauber, 
            'Error_on_Heat_Capacity' : cerror_glauber,
            'Mean_Energy_Kawasaki' : mean_kawasaki,
            'Heat_Capacity_Kawasaki' : c_kasawaki,
            'Error_on_Heat_Capacity_Kawasaki' : cerror_kawasaki
        }

        df = pd.DataFrame(data)

        df.to_csv("/Users/sangwonkang/Documents/ising_simulation_results.dat", index=False, sep='\t')


if __name__ == "__main__":
    """Run the main function"""
    main() 