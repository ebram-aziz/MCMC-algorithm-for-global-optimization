# Author: Ebram Aziz - HM Munich
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm
from scipy.optimize import root

# Set a professional visual style
sns.set_theme(style="ticks", palette="muted")

def format_plot(ax, labels=("t  [s]", "State"), legend=None, loc=(1.02, 0.73)):
    """Formats axes for a clean, academic look."""
    ax.set_xlabel(labels[0], labelpad=15, fontsize=12)
    ax.set_ylabel(labels[1], labelpad=5, fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_position(("outward", 10))
    ax.spines["bottom"].set_position(("outward", 10))
    if legend is not None:
        ax.legend(legend, labelspacing=1.0, frameon=False, loc=loc)
    else:
        ax.legend(labelspacing=1.0, frameon=False, loc=loc)


# %%
# 1. Monte Carlo Area Estimation (Pi)

rng = np.random.default_rng(seed=45)
samples = 100000

x = rng.uniform(0, 1, samples)
y = rng.uniform(0, 1, samples)
mask = (x**2 + y**2) <= 1

x_arc = np.linspace(0, 1, 500)
y_arc = np.sqrt(1 - x_arc**2)

fig, ax = plt.subplots(figsize=(8, 8))

plot_subset = 150000
x_sub, y_sub, mask_sub = x[:plot_subset], y[:plot_subset], mask[:plot_subset]

# Using refined, professional colors
ax.scatter(x_sub[~mask_sub], y_sub[~mask_sub], color="Red", alpha=0.3, s=8, label="Rejected", edgecolors="none")
ax.scatter(x_sub[mask_sub], y_sub[mask_sub], color="royalblue", alpha=0.3, s=8, label="Accepted", edgecolors="none")
ax.plot(x_arc, y_arc, color="black", linewidth=3, label=r"$R^2 = x^2 + y^2$")

format_plot(ax, labels=("x", "y"), loc="upper right")
ax.set_xlim(-0.01, 1.05)
ax.set_ylim(-0.01, 1.05)
ax.set_aspect("equal")
plt.tight_layout()
plt.show()

print(f"Estimated Pi: {4 * mask.sum() / samples}")


# %%
# 2. Convergence of Monte Carlo Estimation

fig, ax = plt.subplots(figsize=(8, 4.5))
samples_arr = np.logspace(2, 7, 10, dtype=int)
max_n = samples_arr[-1]  

ax.axhline(np.pi, color='darkgray', linestyle='--', label=r'$\pi$')

x_mat = np.random.uniform(0, 1, (10, max_n))
y_mat = np.random.uniform(0, 1, (10, max_n))
mask_mat = (x_mat**2 + y_mat**2 <= 1)

running_hits = np.cumsum(mask_mat, axis=1)
extract_indices = samples_arr - 1
hits_at_samples = running_hits[:, extract_indices] 
pi_estimates = 4 * hits_at_samples / samples_arr

col_labels = [f"$10^{int(np.log10(s))}$" for s in samples_arr]
df = pd.DataFrame(pi_estimates, columns=col_labels)

sns.boxplot(data=df, ax=ax, palette="Reds_r", width=0.5, fliersize=0)
sns.stripplot(data=df, ax=ax, color='black', alpha=0.4, size=5, jitter=0.1)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
format_plot(ax, labels=('Sample Size', 'Estimated Area'))
plt.show()


# %%
# 3. Markov Chain: Random Walk


fig, ax = plt.subplots(figsize=(7, 5))

rng = np.random.default_rng(seed=45)
n = 2000

dx = rng.normal(0, 1, n)
dy = rng.normal(0, 1, n)

x = np.cumsum(dx)
y = np.cumsum(dy)

# ax.plot(x_rw, y_rw, marker='o', color="teal", markersize=4, alpha=0.3, label='Random-walk step')
ax.plot(x, y, marker='o', markersize=4, alpha=0.3, label='random-walk step')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False)
plt.show()


# %%
# 4. Markov Chain Evolution & Equilibrium States

P = np.zeros((9, 9))

P[0, 1] = 0.8
P[0, 3] = 0.2
P[1, 0] = 0.3
P[1, 2] = 0.2
P[1, 5] = 0.5
P[2, 1] = 0.6
P[2, 5] = 0.4
P[3, 0] = 0.1
P[3, 1] = 0.1
P[3, 4] = 0.8
P[4, 3] = 0.25
P[4, 6] = 0.75
P[5, 1] = 0.15
P[5, 2] = 0.15
P[5, 7] = 0.35
P[5, 8] = 0.35
P[6, 7] = 1.0
P[7, 4] = 0.3
P[7, 5] = 0.4
P[7, 6] = 0.2
P[7, 8] = 0.1
P[8, 5] = 1.0
P = P.T

x_state = np.zeros(9)
x_state[0] = 1.0

eigvals, eigvecs = np.linalg.eig(P)
idx = np.argmin(np.abs(eigvals - 1))
Q = np.real(eigvecs[:, idx])
Q = np.abs(Q)
Q /= Q.sum()

n_steps = 10
fig, ax = plt.subplots(n_steps, 1, figsize=(7, 15), sharex=True)

for k in range(n_steps):
    x_state = P @ x_state
    x_state = x_state / x_state.sum()

    states = np.arange(1, 10)
    width = 0.30

    ax[k].bar(states - width/2, x_state / x_state.max(), width=width, color="steelblue", alpha=0.7)
    ax[k].bar(states + width/2, Q / Q.max(), width=width, color="coral", alpha=0.7)
    ax[k].text(9.8, 0.8, f'k = {k+1}', fontsize=12)
    ax[k].set_ylim(0, 1.05)
    
    format_plot(ax[k], labels=(r'State $j$', ''))
    if k < n_steps - 1:
        ax[k].set_xlabel('')

ax[-1].set_ylabel('Relative proportions')
ax[-1].legend(['Relative prop in k-th step', 'Equilibrium proportions'], loc=(-0.02, 0.45), frameon=False)
plt.tight_layout()
plt.show()

# %%
# 5. MCMC Metropolis Simulation (Global Optimization)

def f0(x: float, y: float):
    return x**2 - 2 * x + y**4 - 2 * y**2 + y

def f1(x, y):
    return x**2 + x + 2 * y**3 - 2 * y**2 - 1.5 * y - 0.05

def f(x):  
    f0_val = x[0]**2 - 2 * x[0] + x[1]**4 - 2 * x[1]**2 + x[1]
    f1_val = x[0]**2 + x[0] + 2 * x[1]**3 - 2 * x[1]**2 - 1.5 * x[1] - 0.05
    return np.linalg.norm(np.array([f0_val, f1_val]), axis=0)

def level_plot(X, Y):
    plt.close("all")
    Xmin, Xmax = min(X[0], -1.2), max(X[1], 1.75)
    Ymin, Ymax = min(Y[0], -1.75), max(Y[1], 1.75)

    fig, ax = plt.subplots(figsize=(8, 5), layout="tight")
    X_grid = np.linspace(Xmin, Xmax, 300)
    Y_grid = np.linspace(Ymin, Ymax, 300)
    XY_grid = np.meshgrid(X_grid, Y_grid)
    Z = f(XY_grid)
    
    levels = np.logspace(np.log10(Z.min()), np.log10(Z.max()), 70)
    cont = ax.contourf(XY_grid[0], XY_grid[1], Z, cmap="RdBu_r", levels=levels, alpha=0.4, norm=LogNorm())
    ax.contour(XY_grid[0], XY_grid[1], Z, cmap="binary", levels=levels, alpha=0.5, linewidths=np.ones_like(levels) * 0.45, norm=LogNorm())
    
    cbar = plt.colorbar(cont, ticks=np.logspace(-3, np.log10(Z.max()), 7), label=r"$\|f(x,y)\|$")
    cbar.ax.set_yscale("log")

    # Plot constraints/roots with refined colors
    y0_vals = np.linspace(-1.5, 1.35, 150)
    x0_vals = root(f0, np.zeros_like(y0_vals), args=y0_vals, method="hybr", tol=1e-12).x
    ax.plot(x0_vals, y0_vals, label=r"$f_0(x \mid y) = 0$", color="teal", alpha=0.9, lw=2)

    y1_vals = np.linspace(-1.1, 1.54, 150)
    x1_vals = root(f1, np.zeros_like(y1_vals), args=y1_vals, method="hybr", tol=1e-12).x
    ax.plot(x1_vals, y1_vals, label=r"$f_1(x \mid y) = 0$", color="crimson", alpha=0.9, lw=2)

    ax.set_xlabel("x", labelpad=14)
    ax.set_ylabel("y")
    ax.legend(frameon=False, loc=(1.25, 0.85))
    return fig, ax

def metropolis(E1, E0, scale, kT):
    dE = E1 - E0
    if dE <= 0:
        return True
    p = np.exp(-dE / (scale * kT))
    return rng.uniform() < p 

def mcs(f, XY, update_logic=None, update_args=None, msamples=1000, scale=0.25):
    frames = [XY.copy()]
    E0 = f(XY)

    for _ in range(msamples):
        dXY = rng.normal(
            loc=0.0, 
            scale=scale,
            size=XY.shape)
        XY_new = XY + dXY
        E1 = f(XY_new)

        if update_logic(E1, E0, scale, *update_args):
            XY = XY_new
            E0 = E1

        frames.append(XY.copy())
    return XY, np.array(frames)

# Execute MCMC Simulation
XY_init = np.array([0.59219, 1.31228])
metropolis_args = (1.175e-1,)

fig, ax = level_plot([-1.2, 2.75], [-1.75, 1.75])

XY_final, frames = mcs(
    f, 
    XY_init, 
    update_logic=metropolis, 
    update_args=metropolis_args, 
    msamples=3500, 
    scale=0.50
)

# Plot optimization path
ax.plot(frames[:, 0], frames[:, 1], marker='o', markersize=4, c="darkslategray", alpha=0.3, linewidth=0.5)
plt.show()

