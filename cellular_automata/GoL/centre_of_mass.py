import numpy as np
import matplotlib.pyplot as plt
import argparse
from game_of_life import update_life 

def get_com(grid, L):
    """Calculate the centre of mass of a glider"""
    rows, cols = np.where(grid == 1)
    if len(rows) == 0: return np.array([np.nan, np.nan])
    
    def mean_phase(indices, size):
        """Applying the periodic boundary condition for spatial correction"""
        theta = (indices / size) * 2 * np.pi
        xi = np.mean(np.cos(theta))
        zeta = np.mean(np.sin(theta))
        mean_theta = np.arctan2(-zeta, -xi) + np.pi
        return (mean_theta * size) / (2 * np.pi)

    return np.array([mean_phase(rows, L), mean_phase(cols, L)])

def main():
    parser = argparse.ArgumentParser(description="Glider Velocity Tracking")
    parser.add_argument('-size', type=int, default=50, help='size of the system')
    parser.add_argument('-time_step', type=int, default=100, help='number of time steps')
    args = parser.parse_args()

    L = args.size
    grid = np.zeros((L, L), dtype=int)
    mid = L // 2

    # Make a glider at the centre
    glider = np.array([[0, 1, 0], 
                       [0, 0, 1], 
                       [1, 1, 1]])
    grid[mid:mid+3, mid:mid+3] = glider

    com_history = []

    current_unwrapped_com = get_com(grid, L)
    prev_raw_com = current_unwrapped_com.copy()
    com_history.append(current_unwrapped_com.copy())

    # Correct for the warp in the displacement
    for _ in range(args.time_step):
        grid = update_life(grid)
        raw_com = get_com(grid, L)
        
        if np.isnan(raw_com).any(): break 

        # When the glider is at the boundary
        diff = raw_com - prev_raw_com
        for i in range(2):
            if diff[i] > L/2:
                diff[i] -= L
            elif diff[i] < -L/2:
                diff[i] += L
        
        current_unwrapped_com += diff
        com_history.append(current_unwrapped_com.copy())
        prev_raw_com = raw_com.copy()

    com_history = np.array(com_history)
    times = np.arange(len(com_history))

    # Distance
    relative_pos = com_history - com_history[0]
    total_distance = np.sqrt(np.sum(relative_pos**2, axis=1))
    slope_dist, intercept_dist = np.polyfit(times, total_distance, 1)

    # Instantaneous speed
    vel_per_step = np.diff(com_history, axis=0)
    speeds = np.sqrt(np.sum(vel_per_step**2, axis=1))
    ave_speed = np.mean(speeds)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(times, total_distance, label='Total Distance')
    axes[0].plot(times, slope_dist * times + intercept_dist, 
                label=f'Linear Fit (Speed: {slope_dist:.4f})', color='red', ls='--')
    axes[0].set_title("Total Displacement over Time")
    axes[0].set_ylabel("Distance (pixels)")
    axes[0].legend()

    axes[1].plot(speeds, label='Instantaneous Speed', alpha=0.4)
    axes[1].axhline(ave_speed, color='red', ls='--', 
                   label=f'Mean Speed (Average): {ave_speed:.4f}')
    axes[1].set_title("Speed per Time Step")
    axes[1].set_ylabel("Speed (pixels/step)")
    axes[1].legend()

    for ax in axes:
        ax.set_xlabel("Time steps")
        ax.grid(True)

    speeds_padded = np.insert(speeds, 0, 0)

    data_to_save = np.column_stack((times, total_distance, speeds_padded))   
    np.savetxt('/Users/sangwonkang/Documents/UoE/MVP/GoL/com.csv', 
           data_to_save, 
           delimiter=',', 
           header='time_step, distance travelled, instantaneous speed',
           comments='')

    plt.tight_layout()
    plt.savefig('/Users/sangwonkang/Documents/UoE/MVP/GoL/com.png')
    plt.show()

if __name__ == "__main__":
    main()