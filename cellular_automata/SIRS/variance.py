from SIRS import update_sirs
import numpy as np
import matplotlib.pyplot as plt

L = 50
S, I, R = 0, 1, 2
P_IR = 0.5
P_RS = 0.5

def main():
    num_points = 20
    prog = 0
    results = np.zeros((num_points))
    errors = np.zeros(num_points)

    def jackknife(C_true, N_I):
        """Calculate the uncertainty by using jackknife method"""
        n = len(N_I)
        jackknife_means = np.zeros(n)

        for i in range(n):
            resample = np.delete(N_I, i)
            C = (np.mean(resample**2) - np.mean(resample)**2) / (L * L)
            jackknife_means[i] = C

        error = np.sqrt(np.sum((jackknife_means - C_true)**2))
        return error
    

    for i, P_SI in enumerate(np.linspace(0.2, 0.5, num_points)):
        grid = np.random.choice([0, 1, 2], size=(L, L))
        # For equilibrium steps
        for _ in range(100):
            grid = update_sirs(grid, P_SI, P_IR, P_RS)

        N_I = []

        # Rnning the simulation
        for _ in range(10000):
            grid = update_sirs(grid, P_SI, P_IR, P_RS)
            num_I = np.count_nonzero(grid == 1)
            N_I.append(num_I)

        N_I = np.array(N_I)
        results[i] = (np.mean(N_I**2) - np.mean(N_I)**2) / (L * L)
        # Calculate the error
        errors[i] = jackknife(results[i], N_I)
        prog += 1
        print(f"{(prog/num_points)*100:.1f}% done")

    data_to_save = np.column_stack((np.linspace(0.2, 0.5, num_points), results, errors))
    np.savetxt('/Users/sangwonkang/Documents/UoE/MVP/SIRS/countour_results.csv', 
           data_to_save, 
           delimiter=',', 
           header='P_SI, variance, error',
           comments='')

    plt.errorbar(np.linspace(0.2, 0.5, num_points), results, yerr=errors, fmt='o-', capsize=4)
    plt.xlabel('$P_{S \\to I}$')
    plt.ylabel('$Susceptibility$')
    plt.title('SIRS Phase Diagram ($P_{I \\to R} = 0.5$)')
    plt.grid(True, ls='--')
    plt.savefig('/Users/sangwonkang/Documents/UoE/MVP/SIRS/variance.png')
    plt.show()

if __name__ == '__main__':
    main()