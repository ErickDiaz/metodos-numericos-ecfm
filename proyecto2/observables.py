"""
Observables de percolación de sitios en función de p, para varios tamaños de
red L: probabilidad de percolación Π(p), fuerza del cluster más grande
P_∞(p) = ⟨tamaño mayor⟩/N (parámetro de orden), y tamaño medio de cluster
finito S(p) (análogo a la susceptibilidad), comparados con el umbral crítico
numérico de Newman & Ziff (2000).
"""

import numpy as np
import matplotlib.pyplot as plt

from percolation import newman_ziff_run, P_C_SITE


def scan_observables(L, n_samples=200, seed=0):
    """
    Promedia n_samples corridas independientes de Newman-Ziff. Retorna un
    dict con arreglos de tamaño N+1 indexados por p = n/N:
      ps, pi (prob. de percolación), p_inf (parámetro de orden), s (tamaño medio finito)
    """
    N = L * L
    sum_largest = np.zeros(N + 1)
    sum_largest_sq = np.zeros(N + 1)
    sum_sumsq = np.zeros(N + 1)
    sum_spanning = np.zeros(N + 1)

    for k in range(n_samples):
        largest, sumsq, spanning = newman_ziff_run(L, np.random.default_rng(seed + k))
        sum_largest += largest
        sum_largest_sq += largest.astype(np.float64) ** 2
        sum_sumsq += sumsq
        sum_spanning += spanning

    mean_largest = sum_largest / n_samples
    mean_sumsq = sum_sumsq / n_samples
    pi = sum_spanning / n_samples

    finite_sumsq = mean_sumsq - (sum_largest_sq / n_samples)  # <sumsq> - <largest^2>, excluye el cluster mayor
    n_occupied = np.arange(N + 1)  # sitios ocupados en el paso n (no N, que es fijo)
    finite_count = n_occupied - mean_largest
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(finite_count > 0, finite_sumsq / np.maximum(finite_count, 1), 0.0)

    ps = np.arange(N + 1) / N
    p_inf = mean_largest / N
    return {"ps": ps, "pi": pi, "p_inf": p_inf, "s": s}


def plot_observables(Ls, results_by_L, filename="observables.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("Percolación de sitios 2D — Observables vs. p (Newman-Ziff)", fontsize=14)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(Ls)))

    ax = axes[0]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.plot(r["ps"], r["pi"], "-", lw=1.3, color=c, label=f"L={L}")
    ax.axvline(P_C_SITE, color="k", ls="--", lw=1, label=r"$p_c$ (Newman-Ziff)")
    ax.set(xlabel="p", ylabel=r"$\Pi(p)$", title="Probabilidad de percolación")
    ax.legend(fontsize=8)

    ax = axes[1]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.plot(r["ps"], r["p_inf"], "-", lw=1.3, color=c, label=f"L={L}")
    ax.axvline(P_C_SITE, color="k", ls="--", lw=1)
    ax.set(xlabel="p", ylabel=r"$P_\infty(p)$", title="Parámetro de orden (cluster mayor)")
    ax.legend(fontsize=8)

    ax = axes[2]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.plot(r["ps"], r["s"], "-", lw=1.3, color=c, label=f"L={L}")
    ax.axvline(P_C_SITE, color="k", ls="--", lw=1)
    ax.set(xlabel="p", ylabel="S(p)", title="Tamaño medio de cluster finito")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")


if __name__ == "__main__":
    Ls = [16, 32, 64, 128]
    results_by_L = {L: scan_observables(L, n_samples=200) for L in Ls}
    plot_observables(Ls, results_by_L)
