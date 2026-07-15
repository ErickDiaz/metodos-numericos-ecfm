"""
Escalamiento de tamaño finito (finite-size scaling) del modelo de Ising 2D:
extracción de los exponentes críticos γ/ν y β/ν a partir del crecimiento con L
de los picos de susceptibilidad y de la magnetización en T_c, y verificación
mediante un colapso de datos usando los exponentes exactos de Onsager
(β = 1/8, γ = 7/4, ν = 1).
"""

import numpy as np
import matplotlib.pyplot as plt

from ising import T_C_ONSAGER
from thermodynamics import scan_temperature

BETA_EXACT = 1.0 / 8.0
GAMMA_EXACT = 7.0 / 4.0
NU_EXACT = 1.0


# ── Interpolación cuadrática del máximo de una curva discreta ──────────────

def _peak_quadratic(x, y):
    """Ajusta una parábola a los 3 puntos alrededor del máximo discreto de y."""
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
    """Pendiente y ordenada de un ajuste lineal en log-log: log y = slope*log x + b."""
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return slope, intercept


# ── Barrido y extracción de exponentes ──────────────────────────────────────

def run_finite_size_scan(Ls, Ts, n_sweeps=4000, n_therm=1000, seed=0):
    """Corre scan_temperature para cada L; retorna dict L -> resultados."""
    return {L: scan_temperature(L, Ts, n_sweeps, n_therm, seed=seed) for L in Ls}


def extract_exponents(Ls, Ts, results_by_L):
    """
    Extrae:
      - T*(L): temperatura del pico de chi para cada L
      - chi_max(L) ~ L^(gamma/nu)          -> pendiente = gamma/nu
      - m(T_c)(L)  ~ L^(-beta/nu)          -> pendiente = -beta/nu
      - |T*(L) - T_c_Onsager| ~ L^(-1/nu)  -> pendiente = -1/nu
    """
    chi_max = np.empty(len(Ls))
    t_star = np.empty(len(Ls))
    m_at_tc = np.empty(len(Ls))

    for i, L in enumerate(Ls):
        r = results_by_L[L]
        t_star[i], chi_max[i] = _peak_quadratic(Ts, r["chi"])
        idx_tc = np.argmin(np.abs(Ts - T_C_ONSAGER))
        m_at_tc[i] = r["absm"][idx_tc]

    Ls_arr = np.array(Ls, dtype=float)
    gamma_over_nu, _ = _loglog_slope(Ls_arr, chi_max)
    minus_beta_over_nu, _ = _loglog_slope(Ls_arr, m_at_tc)
    minus_inv_nu, _ = _loglog_slope(Ls_arr, np.abs(t_star - T_C_ONSAGER))

    return {
        "t_star": t_star, "chi_max": chi_max, "m_at_tc": m_at_tc,
        "gamma_over_nu": gamma_over_nu,
        "beta_over_nu": -minus_beta_over_nu,
        "inv_nu": -minus_inv_nu,
    }


# ── Gráficas ─────────────────────────────────────────────────────────────

def plot_scaling(Ls, Ts, results_by_L, exponents, filename="finite_size_scaling.png"):
    Ls_arr = np.array(Ls, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Modelo de Ising 2D — Escalamiento de tamaño finito", fontsize=14)

    # (a) chi_max vs L en log-log
    ax = axes[0]
    ax.loglog(Ls_arr, exponents["chi_max"], "o", color="C0")
    fit = np.exp(np.polyval(np.polyfit(np.log(Ls_arr), np.log(exponents["chi_max"]), 1), np.log(Ls_arr)))
    ax.loglog(Ls_arr, fit, "--", color="C0",
              label=fr"pendiente $\gamma/\nu \approx {exponents['gamma_over_nu']:.2f}$"
                    fr" (exacto: {GAMMA_EXACT:.2f})")
    ax.set(xlabel="L", ylabel=r"$\chi_{max}$", title=r"$\chi_{max}(L) \sim L^{\gamma/\nu}$")
    ax.legend(fontsize=8)

    # (b) m(T_c) vs L en log-log
    ax = axes[1]
    ax.loglog(Ls_arr, exponents["m_at_tc"], "o", color="C1")
    fit = np.exp(np.polyval(np.polyfit(np.log(Ls_arr), np.log(exponents["m_at_tc"]), 1), np.log(Ls_arr)))
    ax.loglog(Ls_arr, fit, "--", color="C1",
              label=fr"pendiente $-\beta/\nu \approx {-exponents['beta_over_nu']:.2f}$"
                    fr" (exacto: {-BETA_EXACT:.2f})")
    ax.set(xlabel="L", ylabel=r"$\langle|m|\rangle(T_c)$", title=r"$m(T_c, L) \sim L^{-\beta/\nu}$")
    ax.legend(fontsize=8)

    # (c) colapso de datos con exponentes exactos de Onsager
    ax = axes[2]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(Ls)))
    for L, c in zip(Ls, colors):
        r = results_by_L[L]
        x = (Ts - T_C_ONSAGER) * L ** (1.0 / NU_EXACT)
        y = r["absm"] * L ** (BETA_EXACT / NU_EXACT)
        ax.plot(x, y, "o-", ms=3, lw=1, color=c, label=f"L={L}")
    ax.set(xlabel=r"$(T-T_c)\,L^{1/\nu}$", ylabel=r"$|m|\,L^{\beta/\nu}$",
           title="Colapso de datos (exponentes exactos)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")
    print(f"gamma/nu estimado = {exponents['gamma_over_nu']:.3f} (exacto 7/4 = {GAMMA_EXACT:.3f})")
    print(f"beta/nu  estimado = {exponents['beta_over_nu']:.3f} (exacto 1/8 = {BETA_EXACT:.3f})")
    print(f"1/nu     estimado = {exponents['inv_nu']:.3f} (exacto 1)")


if __name__ == "__main__":
    Ls = [8, 12, 16, 24, 32]
    Ts = np.linspace(1.9, 2.7, 17)
    results_by_L = run_finite_size_scan(Ls, Ts)
    exponents = extract_exponents(Ls, Ts, results_by_L)
    plot_scaling(Ls, Ts, results_by_L, exponents)
