"""
Comparación de dos algoritmos para muestrear observables de percolación en
función de p:

  1. "Ingenuo": para cada valor de p, generar redes aleatorias nuevas desde
     cero y etiquetar clusters con flood-fill (BFS) — el enfoque de libro de
     texto.
  2. Newman-Ziff (2000): un solo barrido de ocupación incremental con
     Union-Find que entrega la curva COMPLETA (los N+1 valores de p posibles)
     en un solo pase, reutilizando el mismo trabajo para todo p.

Esta es la misma idea que comparar Metropolis vs. Wolff en el modelo de
Ising: un algoritmo "ingenuo" de referencia contra uno que explo;ta la
estructura del problema para ser drásticamente más eficiente.
"""

import time

import numpy as np
import matplotlib.pyplot as plt

from percolation import flood_fill_labels, random_lattice
from observables import scan_observables


def naive_scan(L, ps, n_samples, seed=0):
    """Para cada p, genera n_samples redes independientes y relabeliza desde cero."""
    N = L * L
    p_inf = np.empty(len(ps))
    pi = np.empty(len(ps))
    for idx, p in enumerate(ps):
        largest_vals = np.empty(n_samples)
        spanning_vals = np.empty(n_samples)
        for k in range(n_samples):
            occ = random_lattice(L, p, np.random.default_rng(seed + idx * 100_000 + k))
            lg, _, sp = flood_fill_labels(occ, L)
            largest_vals[k] = lg
            spanning_vals[k] = sp
        p_inf[idx] = np.mean(largest_vals) / N
        pi[idx] = np.mean(spanning_vals)
    return {"ps": np.array(ps), "p_inf": p_inf, "pi": pi}


def timed_naive_scan(L, ps, n_samples, seed=0):
    t0 = time.perf_counter()
    result = naive_scan(L, ps, n_samples, seed)
    return result, time.perf_counter() - t0


def timed_newman_ziff_scan(L, ps, n_samples, seed=0):
    t0 = time.perf_counter()
    full = scan_observables(L, n_samples=n_samples, seed=seed)
    elapsed = time.perf_counter() - t0
    idx = (np.array(ps) * (L * L)).round().astype(int)
    result = {"ps": full["ps"][idx], "p_inf": full["p_inf"][idx], "pi": full["pi"][idx]}
    return result, elapsed


def compare_timing(L, n_p_values_list, n_samples=50, seed=0):
    """Tiempo de ambos algoritmos al pedir una curva con distinto número de valores de p."""
    t_naive, t_nz = [], []
    for n_p in n_p_values_list:
        ps = np.linspace(0.2, 0.9, n_p)
        _, t1 = timed_naive_scan(L, ps, n_samples, seed)
        _, t2 = timed_newman_ziff_scan(L, ps, n_samples, seed)
        t_naive.append(t1)
        t_nz.append(t2)
    return np.array(t_naive), np.array(t_nz)


def plot_comparison(L, n_p_values_list, t_naive, t_nz, ps_check, naive_result, nz_result,
                     filename="algorithm_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle(f"Ingenuo (flood-fill por p) vs. Newman-Ziff incremental — L={L}", fontsize=13)

    ax = axes[0]
    ax.plot(n_p_values_list, t_naive, "o-", color="C3", label="Ingenuo (flood-fill por p)")
    ax.plot(n_p_values_list, t_nz, "s-", color="C0", label="Newman-Ziff (barrido único)")
    ax.set(xlabel="Número de valores de p solicitados", ylabel="Tiempo (s)",
           title="Costo de obtener la curva completa")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(naive_result["ps"], naive_result["p_inf"], "o", color="C3", ms=5, label="Ingenuo")
    ax.plot(nz_result["ps"], nz_result["p_inf"], "s", color="C0", ms=4, mfc="none", label="Newman-Ziff")
    ax.set(xlabel="p", ylabel=r"$P_\infty(p)$", title="Verificación: ambos coinciden")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")
    speedup = t_naive[-1] / t_nz[-1]
    print(f"Con {n_p_values_list[-1]} valores de p: ingenuo={t_naive[-1]:.2f}s, "
          f"Newman-Ziff={t_nz[-1]:.2f}s -> speedup ~{speedup:.1f}x")


if __name__ == "__main__":
    L = 48
    n_p_values_list = [5, 10, 20, 40, 80]
    t_naive, t_nz = compare_timing(L, n_p_values_list, n_samples=50)

    ps_check = np.linspace(0.2, 0.9, 20)
    naive_result = naive_scan(L, ps_check, n_samples=200)
    nz_result, _ = timed_newman_ziff_scan(L, ps_check, n_samples=200)

    plot_comparison(L, n_p_values_list, t_naive, t_nz, ps_check, naive_result, nz_result)
