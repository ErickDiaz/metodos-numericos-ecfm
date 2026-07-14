"""
Escalamiento de tamaño finito de la percolación de sitios 2D: extracción de
los exponentes críticos γ/ν y β/ν a partir del crecimiento con L del pico de
S(p) y de P_∞ en p_c, y verificación mediante colapso de datos usando los
exponentes exactos conocidos (β = 5/36, γ = 43/18, ν = 4/3).
"""

import numpy as np
import matplotlib.pyplot as plt

from percolation import P_C_SITE, BETA_EXACT, GAMMA_EXACT, NU_EXACT
from observables import scan_observables


def _peak_quadratic(x, y):
    i = np.argmax(y)
    i = min(max(i, 1), len(y) - 2)
    x0, x1, x2 = x[i - 1], x[i], x[i + 1]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
    x_peak = -b / (2 * a)
    c = y1 - a * x1**2 - b * x1
    y_peak = a * x_peak**2 + b * x_peak + c
    return x_peak, y_peak


def _loglog_slope(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return slope, intercept


def extract_exponents(Ls, results_by_L):
    """
    Extrae:
      - p*(L): ubicación del pico de S(p)
      - S_max(L) ~ L^(gamma/nu)          -> pendiente = gamma/nu
      - P_inf(p_c, L)  ~ L^(-beta/nu)    -> pendiente = -beta/nu
      - |p*(L) - p_c| ~ L^(-1/nu)        -> pendiente = -1/nu
    """
    s_max = np.empty(len(Ls))
    p_star = np.empty(len(Ls))
    p_inf_at_pc = np.empty(len(Ls))

    for i, L in enumerate(Ls):
        r = results_by_L[L]
        p_star[i], s_max[i] = _peak_quadratic(r["ps"], r["s"])
        # interpolado (no el punto de grilla más cercano) para que el sesgo de
        # discretización en p sea consistente con la interpolación cuadrática
        # ya usada para el pico de S(p), especialmente relevante en L chicos
        # donde el espaciado de grilla 1/L² es más grueso.
        p_inf_at_pc[i] = np.interp(P_C_SITE, r["ps"], r["p_inf"])

    Ls_arr = np.array(Ls, dtype=float)
    gamma_over_nu, _ = _loglog_slope(Ls_arr, s_max)
    minus_beta_over_nu, _ = _loglog_slope(Ls_arr, p_inf_at_pc)
    minus_inv_nu, _ = _loglog_slope(Ls_arr, np.abs(p_star - P_C_SITE))

    return {
        "p_star": p_star, "s_max": s_max, "p_inf_at_pc": p_inf_at_pc,
        "gamma_over_nu": gamma_over_nu,
        "beta_over_nu": -minus_beta_over_nu,
        "inv_nu": -minus_inv_nu,
    }


def plot_scaling(Ls, results_by_L, exponents, filename="finite_size_scaling.png"):
    Ls_arr = np.array(Ls, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Percolación de sitios 2D — Escalamiento de tamaño finito", fontsize=14)

    ax = axes[0]
    ax.loglog(Ls_arr, exponents["s_max"], "o", color="C0")
    fit = np.exp(np.polyval(np.polyfit(np.log(Ls_arr), np.log(exponents["s_max"]), 1), np.log(Ls_arr)))
    ax.loglog(Ls_arr, fit, "--", color="C0",
              label=fr"pendiente $\gamma/\nu \approx {exponents['gamma_over_nu']:.2f}$"
                    fr" (exacto: {GAMMA_EXACT/NU_EXACT:.2f})")
    ax.set(xlabel="L", ylabel=r"$S_{max}$", title=r"$S_{max}(L) \sim L^{\gamma/\nu}$")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(Ls_arr, exponents["p_inf_at_pc"], "o", color="C1")
    fit = np.exp(np.polyval(np.polyfit(np.log(Ls_arr), np.log(exponents["p_inf_at_pc"]), 1), np.log(Ls_arr)))
    ax.loglog(Ls_arr, fit, "--", color="C1",
              label=fr"pendiente $-\beta/\nu \approx {-exponents['beta_over_nu']:.2f}$"
                    fr" (exacto: {-BETA_EXACT/NU_EXACT:.2f})")
    ax.set(xlabel="L", ylabel=r"$P_\infty(p_c, L)$", title=r"$P_\infty(p_c, L) \sim L^{-\beta/\nu}$")
    ax.legend(fontsize=8)

    ax = axes[2]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(Ls)))
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        x = (r["ps"] - P_C_SITE) * L ** (1.0 / NU_EXACT)
        y = r["p_inf"] * L ** (BETA_EXACT / NU_EXACT)
        mask = np.abs(x) < 6
        ax.plot(x[mask], y[mask], "-", lw=1.2, color=c, label=f"L={L}")
    ax.set(xlabel=r"$(p-p_c)\,L^{1/\nu}$", ylabel=r"$P_\infty\,L^{\beta/\nu}$",
           title="Colapso de datos (región crítica, exponentes exactos)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")
    print(f"gamma/nu estimado = {exponents['gamma_over_nu']:.3f} (exacto {GAMMA_EXACT/NU_EXACT:.3f})")
    print(f"beta/nu  estimado = {exponents['beta_over_nu']:.3f} (exacto {BETA_EXACT/NU_EXACT:.3f})")
    print(f"1/nu     estimado = {exponents['inv_nu']:.3f} (exacto {1/NU_EXACT:.3f})")


if __name__ == "__main__":
    Ls = [8, 16, 32, 64, 128]
    results_by_L = {L: scan_observables(L, n_samples=200) for L in Ls}
    exponents = extract_exponents(Ls, results_by_L)
    plot_scaling(Ls, results_by_L, exponents)
