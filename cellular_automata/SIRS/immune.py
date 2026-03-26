import numpy as np
import matplotlib.pyplot as plt

def update_sirs(grid, P_SI, P_IR, P_RS, immune_mask):
    """Update the grid for SIRS model but with immunity"""
    S, I, R = 0, 1, 2
    L, _ = grid.shape 

    new_grid = grid.copy()

    up = np.roll(grid, 1, axis=0)
    down = np.roll(grid, -1, axis=0)
    left = np.roll(grid, 1, axis=1)
    right = np.roll(grid, -1, axis=1)

    has_infected_neighbour = (up == I) | (down == I) | (left == I) | (right == I)

    mask_S_to_I = (grid == S) & has_infected_neighbour & (np.random.rand(L, L) < P_SI) & ~immune_mask
    mask_I_to_R = (grid == I) & (np.random.rand(L, L) < P_IR)
    mask_R_to_S = (grid == R) & (np.random.rand(L, L) < P_RS) & ~immune_mask

    new_grid[mask_S_to_I] = I
    new_grid[mask_I_to_R] = R
    new_grid[mask_R_to_S] = S

    return new_grid

def main():
    L = 50
    f_im_range = np.linspace(0, 1, 50)
    results = []

    for f_im in f_im_range:
        num_I = []
        grid = np.random.choice([0, 1, 2], size=(L, L))

        # Set for the immunity
        immune_mask = np.random.rand(L, L) < f_im
        grid[immune_mask] = 2 

        # Equilibrium stesps
        for _ in range(100):
            grid = update_sirs(grid, 0.5, 0.5, 0.5, immune_mask)

        # Run the simulation
        for i in range(1000):
            grid = update_sirs(grid, 0.5, 0.5, 0.5, immune_mask)
            num_I.append(np.count_nonzero(grid == 1))

        results.append(np.mean(num_I) / (L * L))

    data_to_save = np.column_stack((f_im_range, results))
    np.savetxt('/Users/sangwonkang/Documents/UoE/MVP/SIRS/immune_system.csv', 
           data_to_save, 
           delimiter=',', 
           header='f_im, avg_infected',
           comments='')

    plt.plot(f_im_range, results, 'o-', markersize=4)
    plt.grid(True)
    plt.title("Infinitely efficient vaccination case")
    plt.xlabel("The fraction of immunity")
    plt.ylabel("The average infected fraction")
    plt.tight_layout()
    plt.savefig('Users/sangwonkang/Documents/UoE/MVP/SIRS/immune_system.png')
    plt.show()

if __name__ == "__main__":
    main()