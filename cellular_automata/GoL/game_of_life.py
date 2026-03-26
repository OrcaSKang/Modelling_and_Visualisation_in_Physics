import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import argparse

def update_life(matrix):
    """
    Apply the rule of game of life and update the grid
    """
    total_neighbors = (
        np.roll(matrix, 1, axis=0) + np.roll(matrix, -1, axis=0) +
        np.roll(matrix, 1, axis=1) + np.roll(matrix, -1, axis=1) +
        np.roll(np.roll(matrix, 1, axis=0), 1, axis=1) +
        np.roll(np.roll(matrix, 1, axis=0), -1, axis=1) +
        np.roll(np.roll(matrix, -1, axis=0), 1, axis=1) +
        np.roll(np.roll(matrix, -1, axis=0), -1, axis=1)
    )

    new_matrix = matrix.copy()

    new_matrix[(matrix == 1) & ((total_neighbors < 2) | (total_neighbors > 3))] = 0

    new_matrix[(matrix == 0) & (total_neighbors == 3)] = 1
    
    return new_matrix

def main():
    parser = argparse.ArgumentParser(description="Game of Life Simulation")

    parser.add_argument('-size', type=int, default=50, help='size of the system')
    parser.add_argument('-type', type=str, choices=['random', 'blinker', 'glider'], default='blinker', help='initial condition')

    args = parser.parse_args()

    # Initialisation
    grid = np.zeros((args.size, args.size), dtype=int)
    mid = args.size // 2

    size = args.size
    if args.type == 'random':
        grid = np.random.choice([0, 1], size=(size, size), p=[0.5, 0.5])
    elif args.type == 'blinker':
        grid[mid, mid-1:mid+2] = 1
    elif args.type == 'glider':
        glider = np.array([[0, 1, 0],
                           [0, 0, 1],
                           [1, 1, 1]])
        grid[mid:mid+3, mid:mid+3] = glider

    fig, ax = plt.subplots(figsize=(6, 6))
    img = ax.imshow(grid, cmap='binary', interpolation='nearest')
    ax.set_title("Game of Life")

    def animate(frame):
        nonlocal grid
        grid = update_life(grid)
        img.set_data(grid)
        return [img]

    ani = animation.FuncAnimation(fig, animate, frames=200, interval=50, blit=True)
    
    plt.show()

if __name__ == "__main__":
    main()