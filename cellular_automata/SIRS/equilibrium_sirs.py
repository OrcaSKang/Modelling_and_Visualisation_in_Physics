import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
from SIRS import update_sirs

L = 50
S, I, R = 0, 1, 2
CMAP = ListedColormap(['white', 'red', 'midnightblue'])

scenarios = {
    "Absorbing (S-only)": (0.15, 0.5, 0.1),
    "Dynamic Equilibrium": (0.5, 0.2, 0.1),
    "Cyclic Waves": (1, 0.1, 0.01)
}

# Initialisation
grids = [np.zeros((L, L), dtype=int) for _ in range(3)]
for g in grids:
    g[L//2-2:L//2+2, L//2-2:L//2+2] = I

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
imgs = []
params_list = list(scenarios.values())

# Set the simulation plot
for i, (title, params) in enumerate(scenarios.items()):
    imgs.append(axes[i].imshow(grids[i], cmap=CMAP, vmin=0, vmax=2))
    axes[i].set_title(f"{title}\nSI:{params[0]}, IR:{params[1]}, RS:{params[2]}")
    axes[i].axis('off')

def update(frame):
    for i in range(3):
        p_si, p_ir, p_rs = params_list[i]
        grids[i] = update_sirs(grids[i], p_si, p_ir, p_rs)
        imgs[i].set_data(grids[i])
    return imgs

ani = animation.FuncAnimation(fig, update, frames=200, interval=50, blit=True)
plt.tight_layout()
plt.show()