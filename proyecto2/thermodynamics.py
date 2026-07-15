"""
Observables termodinámicos del modelo de Ising 2D en función de la temperatura:
magnetización, energía, calor específico y susceptibilidad, para varios
tamaños de lattice L, comparados con la temperatura crítica exacta de Onsager.
"""

import numpy as np
import matplotlib.pyplot as plt

from ising import run_metropolis, T_C_ONSAGER


# ── Estimadores con barras de error (bloques / jackknife) ──────────────────

def _block_mean_err(x, n_blocks=20):
    x = np.asarray(x)
    n = len(x) - (len(x) % n_blocks)
    means = x[:n].reshape(n_blocks, -1).mean(axis=1)
    return means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)


def _jackknife(e, m, T, N, func, n_blocks=20):
    """Error de una cantidad derivada (no lineal en los datos) por jackknife por bloques."""
    n = len(e) - (len(e) % n_blocks)
    e_blocks = e[:n].reshape(n_blocks, -1)
    m_blocks = m[:n].reshape(n_blocks, -1)
    estimates = np.array([
        func(np.delete(e_blocks, k, axis=0).ravel(),
             np.delete(m_blocks, k, axis=0).ravel(), T, N)
        for k in range(n_blocks)
    ])
    mean = func(e[:n], m[:n], T, N)
    err = np.sqrt((n_blocks - 1) * np.mean((estimates - estimates.mean()) ** 2))
    return mean, err


def _specific_heat(e, m, T, N):
    return N * (np.mean(e ** 2) - np.mean(e) ** 2) / T ** 2


def _susceptibility(e, m, T, N):
    absm = np.abs(m)
    return N * (np.mean(m ** 2) - np.mean(absm) ** 2) / T


# ── Barrido en temperatura ───────────────────────────────────────────────────

def scan_temperature(L, Ts, n_sweeps=4000, n_therm=1000, J=1.0, seed=0, n_blocks=20):
    """
    Corre Metropolis para cada T en Ts y calcula <e>, <|m|>, c, chi con sus
    errores estadísticos. Retorna un dict de arreglos, todos de tamaño len(Ts).
    """
    N = L * L
    out = {k: np.empty(len(Ts)) for k in
           ("e", "e_err", "absm", "absm_err", "c", "c_err", "chi", "chi_err")}

    for idx, T in enumerate(Ts):
        E, M = run_metropolis(L, T, n_sweeps, n_therm, J=J, seed=seed + idx)

        out["e"][idx], out["e_err"][idx] = _block_mean_err(E, n_blocks)
        out["absm"][idx], out["absm_err"][idx] = _block_mean_err(np.abs(M), n_blocks)
        out["c"][idx], out["c_err"][idx] = _jackknife(E, M, T, N, _specific_heat, n_blocks)
        out["chi"][idx], out["chi_err"][idx] = _jackknife(E, M, T, N, _susceptibility, n_blocks)

    return out


# ── Gráfica ───────────────────────────────────────────────────────────────

def plot_thermodynamics(Ls, Ts, results_by_L, filename="thermodynamics.png"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Modelo de Ising 2D — Observables termodinámicos (Metropolis)", fontsize=14)

    labels = [f"L={L}" for L in Ls]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(Ls)))

    ax = axes[0, 0]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.errorbar(Ts, r["e"], yerr=r["e_err"], fmt="o-", ms=3, lw=1, color=c, label=f"L={L}")
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1, label=r"$T_c$ (Onsager)")
    ax.set(xlabel="T", ylabel="⟨e⟩ = ⟨E⟩/N", title="Energía por espín")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.errorbar(Ts, r["absm"], yerr=r["absm_err"], fmt="o-", ms=3, lw=1, color=c, label=f"L={L}")
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1)
    ax.set(xlabel="T", ylabel="⟨|m|⟩ = ⟨|M|⟩/N", title="Magnetización por espín")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.errorbar(Ts, r["c"], yerr=r["c_err"], fmt="o-", ms=3, lw=1, color=c, label=f"L={L}")
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1)
    ax.set(xlabel="T", ylabel="c = C/N", title="Calor específico")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        ax.errorbar(Ts, r["chi"], yerr=r["chi_err"], fmt="o-", ms=3, lw=1, color=c, label=f"L={L}")
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1)
    ax.set(xlabel="T", ylabel=r"$\chi$", title="Susceptibilidad magnética")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")


if __name__ == "__main__":
    Ls = [8, 16, 24]
    Ts = np.linspace(1.6, 3.0, 21)
    results_by_L = {L: scan_temperature(L, Ts) for L in Ls}
    plot_thermodynamics(Ls, Ts, results_by_L)
