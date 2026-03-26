from SIRS import update_sirs
import numpy as np
import matplotlib.pyplot as plt

# Initial conditions
L = 50
S, I, R = 0, 1, 2
P_IR = 0.5


def main():
    prog = 0
    results = np.zeros((21, 21))

    for i, P_SI in enumerate(np.arange(0, 1.05, 0.05)):
        for j, P_RS in enumerate(np.arange(0, 1.05, 0.05)):
            # Initialisation
            grid = np.random.choice([0, 1, 2], size=(L, L))
            # For equilibrium steps
            for _ in range(100):
                grid = update_sirs(grid, P_SI, P_IR, P_RS)

            N_I = []

            # Actual running
            for _ in range(1000):
                grid = update_sirs(grid, P_SI, P_IR, P_RS)
                num_I = np.count_nonzero(grid == 1)
                N_I.append(num_I)

            results[j][i] = np.mean(N_I) / (L * L)
            prog += 1
            print(f"{(prog/441)*100:.1f}% done")

    plt.imshow(results, 
           origin='lower', 
           extent=[0, 1, 0, 1], 
           interpolation='nearest', 
           aspect='auto', 
           cmap='magma')
    
    np.savetxt('/Users/sangwonkang/Documents/UoE/MVP/SIRS//heatmap_results.csv', results[::-1], delimiter=',')

    plt.colorbar(label='Average Fraction of Infected Sites <I>/N')
    plt.xlabel('$P_{S \\to I}$')
    plt.ylabel('$P_{R \\to S}$')
    plt.title('SIRS Phase Diagram ($P_{I \\to R} = 0.5$)')
    plt.savefig('/Users/sangwonkang/Documents/UoE/MVP/SIRS/heatmap.png')
    plt.show()

if __name__ == '__main__':
    main()