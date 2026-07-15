"""
Comparación de "critical slowing down" entre el algoritmo de Metropolis
(actualización local, un espín a la vez) y el algoritmo de cluster de Wolff,
en el punto crítico T_c del modelo de Ising 2D.

El tiempo de autocorrelación integrado escala como tau ~ L^z; los
algoritmos de cluster reducen drásticamente el exponente dinámico z
respecto a la dinámica de espín único.
"""

import numpy as np
import matplotlib.pyplot as plt

from ising import run_metropolis, run_wolff, T_C_ONSAGER


# ── Función y tiempo de autocorrelación ─────────────────────────────────────

def autocorrelation_function(x, max_lag):
    """Autocorrelación normalizada rho(t) de una serie temporal x, t=0..max_lag-1."""
    x = np.asarray(x) - np.mean(x)
    var = np.dot(x, x) / len(x)
    if var == 0:
        return np.zeros(max_lag)
    return np.array([
        np.dot(x[:len(x) - t], x[t:]) / (len(x) - t) / var
        for t in range(max_lag)
    ])


def integrated_autocorr_time(rho, c=5.0):
    """
    Tiempo de autocorrelación integrado con ventana autoconsistente de Sokal:
    tau(M) = 0.5 + sum_{t=1}^{M} rho(t), evaluado en el menor M tal que
    M >= c * tau(M). Se acota en 0.5 (mínimo teórico: proceso sin memoria).
    """
    tau = 0.5
    for m in range(1, len(rho)):
        tau += rho[m]
        if m >= c * tau:
            return max(tau, 0.5)
    return max(tau, 0.5)  # ventana agotada: subestimación, se necesitarían más datos


# ── Medición de tau para cada algoritmo (promediando varias cadenas) ────────

def measure_tau_metropolis(L, T, n_sweeps=20000, n_therm=2000, n_repeats=3, seed=0):
    max_lag = min(n_sweeps // 4, 3000)
    rhos = []
    for r in range(n_repeats):
        _, M = run_metropolis(L, T, n_sweeps, n_therm, seed=seed + 1000 * r)
        rhos.append(autocorrelation_function(M, max_lag))
    return integrated_autocorr_time(np.mean(rhos, axis=0))


def measure_tau_wolff(L, T, n_steps=3000, n_therm=300, n_repeats=3, seed=0):
    max_lag = min(n_steps // 4, 500)
    rhos = []
    for r in range(n_repeats):
        _, M, _ = run_wolff(L, T, n_steps, n_therm, seed=seed + 1000 * r)
        rhos.append(autocorrelation_function(M, max_lag))
    return integrated_autocorr_time(np.mean(rhos, axis=0))


def scan_dynamical_exponent(Ls, T=T_C_ONSAGER, seed=0):
    tau_metropolis = np.array([measure_tau_metropolis(L, T, seed=seed + i) for i, L in enumerate(Ls)])
    tau_wolff = np.array([measure_tau_wolff(L, T, seed=seed + i) for i, L in enumerate(Ls)])
    return tau_metropolis, tau_wolff


# ── Gráfica ─────────────────────────────────────────────────────────────────

def plot_critical_slowdown(Ls, tau_metropolis, tau_wolff, filename="critical_slowdown.png"):
    Ls_arr = np.array(Ls, dtype=float)
    z_metropolis, b_metropolis = np.polyfit(np.log(Ls_arr), np.log(tau_metropolis), 1)

    # Si tau_wolff quedó pegado al piso de resolución (0.5) para todos los L,
    # un ajuste de potencia no tiene sentido: se reporta como límite, no como ley de escala.
    wolff_at_floor = np.allclose(tau_wolff, 0.5)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.loglog(Ls_arr, tau_metropolis, "o", color="C3", label="Metropolis (datos)")
    ax.loglog(Ls_arr, np.exp(b_metropolis) * Ls_arr ** z_metropolis, "--", color="C3",
              label=fr"Metropolis: $\tau \sim L^{{{z_metropolis:.2f}}}$")
    ax.loglog(Ls_arr, tau_wolff, "s", color="C0",
              label="Wolff (datos, en el piso de resolución $\\tau=0.5$)" if wolff_at_floor
                    else "Wolff (datos)")
    if not wolff_at_floor:
        z_wolff, b_wolff = np.polyfit(np.log(Ls_arr), np.log(tau_wolff), 1)
        ax.loglog(Ls_arr, np.exp(b_wolff) * Ls_arr ** z_wolff, "--", color="C0",
                  label=fr"Wolff: $\tau \sim L^{{{z_wolff:.2f}}}$")
    else:
        z_wolff = 0.0
        ax.axhline(0.5, color="C0", ls="--", alpha=0.7)
    ax.set(xlabel="L", ylabel=r"$\tau_{int}$ (en pasos MC del propio algoritmo)",
           title=fr"Critical slowing down en $T_c$ (modelo de Ising 2D)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")
    print(f"z (Metropolis) = {z_metropolis:.3f}  [literatura: ~2.1-2.2]")
    if wolff_at_floor:
        print("Wolff: tau <= 0.5 (piso de resolución) para todos los L probados "
              "-> consistente con z_Wolff ~ 0.2-0.35 (literatura), no resoluble con esta estadística.")
    else:
        print(f"z (Wolff)      = {z_wolff:.3f}  [literatura: ~0.2-0.35]")
    return z_metropolis, z_wolff


if __name__ == "__main__":
    Ls = [8, 16, 24, 32, 48]
    tau_metropolis, tau_wolff = scan_dynamical_exponent(Ls)
    plot_critical_slowdown(Ls, tau_metropolis, tau_wolff)
