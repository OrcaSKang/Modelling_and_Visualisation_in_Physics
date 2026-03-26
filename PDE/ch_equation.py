import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import csv


def update_ch(phi, dt, dx, a=1.0, kappa=1, M=1.0):
    def laplacian(field):
        up = np.roll(field, 1, axis=0)
        down = np.roll(field, -1, axis=0)
        left = np.roll(field, 1, axis=1)
        right = np.roll(field, -1, axis=1)
        return (up + down + left + right - 4 * field) / (dx**2)

    mu = - (phi - phi**3) - (kappa / a) * laplacian(phi)
    new_phi = phi + dt * M * laplacian(mu)

    return new_phi


def calculate_free_energy(phi, dx, a=1.0, kappa=1.0):
    f_bulk = - (1 / 2) * (phi**2) + (1 / 4) * (phi**4)

    up = np.roll(phi, 1, axis=0)
    down = np.roll(phi, -1, axis=0)
    left = np.roll(phi, 1, axis=1)
    right = np.roll(phi, -1, axis=1)

    # grad_x, grad_y = np.gradient(phi, dx)                 No priodic boundary condition

    grad_x = (right - left) / (2 * dx)
    grad_y = (up - down) / (2 * dx)

    f_interface = 0.5 * (kappa / a) * (grad_x**2 + grad_y**2)
    total_energy = np.sum(f_bulk + f_interface)

    return total_energy


def plot_energy_density(phi_0, dt, dx, N, step):
    total_energy = []
    phi = phi_0 + 0.1 * np.random.uniform(-1, 1, (N, N))
    
    for i in range(step):
        phi = update_ch(phi, dt, dx) 
        current_energy = calculate_free_energy(phi, dx)
        total_energy.append(current_energy)
        if i % 1000 == 0:
            print(f"Step {i}: Energy = {current_energy}")

    plt.figure(figsize=(8, 6))
    plt.plot(total_energy)
    plt.xlabel("Time Step")
    plt.ylabel("Total Free Energy")
    plt.title("Free Energy Minimisation over Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/ch_equation_0")
    plt.show()

    with open('ch_equation_0.csv', 'w', newline='') as f:
        writer = csv.writer(f) 
        writer.writerow(['time step', 'total energy'])
    
        # record energy
        for w, h in enumerate(total_energy):
            writer.writerow([w, h])


def main():
    N = 100     
    dx = 1.0    
    dt = 0.01   
    phi_0 = 0
    step = 50000

    phi = phi_0 + 0.1 * np.random.uniform(-1, 1, (N, N))

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(phi, cmap='RdBu', vmin=-1, vmax=1, animated=True, origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    ax.set_title("Cahn-Hilliard Phase Separation")

    def animate(frame):
        nonlocal phi
        for _ in range(100): 
            phi = update_ch(phi, dt, dx, a=1.0, kappa=1, M=1.0)
        im.set_data(phi)
        return [im]

    ani = animation.FuncAnimation(fig, animate, frames=1000, interval=20, blit=True)
    plt.tight_layout()
    plt.show()
    

    plot_energy_density(phi_0, dt, dx, N, step)


if __name__ == "__main__":
    main()