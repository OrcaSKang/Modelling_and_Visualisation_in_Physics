import numpy as np
import matplotlib.pyplot as plt
import argparse
from game_of_life import update_life


def main():
    parser = argparse.ArgumentParser(description="Game of Life - Equilibrium Distribution")
    parser.add_argument('-size', type=int, default=50, help='size of the system')
    parser.add_argument('-sims', type=int, default=500, help='total number of simulations')
    args = parser.parse_args()

    equi_times = []
    img_path = "/Users/sangwonkang/Documents/UoE/MVP/GoL/equilibrium_distribution.png"

    print(f"Start: Run {args.sims} of simulations in total. (size: {args.size}x{args.size})")

    for i in range(args.sims):
        # Initialisation
        grid = np.random.choice([0, 1], size=(args.size, args.size), p=[0.5, 0.5])
        history = []
        current_step = 0

        while True:
            grid = update_life(grid)
            active_count = np.sum(grid)

            history.append(active_count)
            # To avoid saving too many history (for memory usage)
            if len(history) > 10:
                history.pop(0)

            # Condition for the equilibrium
            is_equilibrated = len(history) >= 10 and (len(set(history)) <= 2)

            if is_equilibrated or current_step >= 5000:
                equi_times.append(current_step)
                
                if (i + 1) % 10 == 0:
                    print(f"Progress: {i + 1}/{args.sims} completed (equilibrium step: {current_step})")
                break
            
            current_step += 1

    print("End of the simulations")

    np.savetxt('/Users/sangwonkang/Documents/UoE/MVP/GoL/equilibrium_results.csv', 
           equi_times, 
           delimiter=',', 
           header='equilibration time',
           comments='')

    plt.figure(figsize=(10, 6))
    plt.hist(equi_times, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(f"Distribution of Time to Equilibrate (N={args.sims}, Size={args.size})")
    plt.xlabel("Steps to Equilibrate")
    plt.ylabel("Frequency")
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.savefig(img_path)
    print(f"Saved to: {img_path}")
    plt.show()

if __name__ == "__main__":
    main()