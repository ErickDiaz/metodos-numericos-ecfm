"""
Análisis de caos en el péndulo doble: separación del péndulo sombra
y estimación del mayor exponente de Lyapunov.
Genera separacion_sombra.png y phase_space_double.png.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

G = 9.81

CHAOS_PRESETS = [
    {"name": "Ordenado",       "t1":  20, "t2":  20},
    {"name": "Transición",     "t1":  80, "t2":  80},
    {"name": "Caótico",        "t1": 120, "t2": 150},
    {"name": "Caos fuerte",    "t1": 160, "t2": 170},
    {"name": "Casi invertido", "t1": 175, "t2": 179},
]

SHADOW_DELTA = 1e-3   # rad


# ── Ecuaciones del péndulo doble ──────────────────────────────────────────────

def dp_accel(t, q, v, L1=1.0, L2=0.8, m1=1.0, m2=1.0):
    """q=[θ1,θ2], v=[ω1,ω2] → [α1,α2]."""
    t1, t2 = q
    w1, w2 = v
    d  = t1 - t2
    cd, sd = np.cos(d), np.sin(d)
    denom = (m1 + m2) * L1 - m2 * L1 * cd**2

    a1 = (-m2 * L1 * w1**2 * sd * cd
          + m2 * G * np.sin(t2) * cd
          - m2 * L2 * w2**2 * sd
          - (m1 + m2) * G * np.sin(t1)) / denom

    a2 = (m2 * L2 * w2**2 * sd * cd
          + (m1 + m2) * G * np.sin(t1) * cd
          + (m1 + m2) * L1 * w1**2 * sd
          - (m1 + m2) * G * np.sin(t2)) / ((L2 / L1) * denom)
    return np.array([a1, a2])


def dp_ode(t, y, L1=1.0, L2=0.8, m1=1.0, m2=1.0):
    q, v = y[::2], y[1::2]
    a = dp_accel(t, q, v, L1, L2, m1, m2)
    out = np.empty_like(y)
    out[::2]  = v
    out[1::2] = a
    return out


def rk4_step(f, t, y, dt):
    k1 = f(t,        y)
    k2 = f(t + dt/2, y + dt/2 * k1)
    k3 = f(t + dt/2, y + dt/2 * k2)
    k4 = f(t + dt,   y + dt   * k3)
    return y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)


def bob2_pos(y, L1=1.0, L2=0.8):
    t1, _, t2, _ = y
    x1 = L1 * np.sin(t1);  y1 = L1 * np.cos(t1)
    return np.array([x1 + L2 * np.sin(t2), y1 + L2 * np.cos(t2)])


# ── Simulación ────────────────────────────────────────────────────────────────

def simulate_shadow(preset, T=15.0, dt=0.005):
    t1 = np.radians(preset["t1"])
    t2 = np.radians(preset["t2"])
    y0  = np.array([t1, 0.0, t2, 0.0])
    y0s = np.array([t1 + SHADOW_DELTA, 0.0, t2, 0.0])

    steps = int(T / dt)
    t_arr = np.zeros(steps + 1)
    sep   = np.zeros(steps + 1)
    th1   = np.zeros(steps + 1)
    om1   = np.zeros(steps + 1)
    th2   = np.zeros(steps + 1)
    om2   = np.zeros(steps + 1)

    y, ys = y0.copy(), y0s.copy()
    t_arr[0] = 0.0
    sep[0]   = np.linalg.norm(bob2_pos(y) - bob2_pos(ys))
    th1[0], om1[0], th2[0], om2[0] = y[0], y[1], y[2], y[3]

    t = 0.0
    for i in range(steps):
        y  = rk4_step(dp_ode, t, y,  dt)
        ys = rk4_step(dp_ode, t, ys, dt)
        t += dt
        t_arr[i+1] = t
        sep[i+1]   = np.linalg.norm(bob2_pos(y) - bob2_pos(ys))
        th1[i+1], om1[i+1] = y[0], y[1]
        th2[i+1], om2[i+1] = y[2], y[3]

    return t_arr, sep, th1, om1, th2, om2


# ── Estimación de λ₁ (regresión lineal en escala log) ────────────────────────

def lyapunov_estimate(t_arr, sep):
    """
    Ajusta ln d(t) vs. t solo en la fase de crecimiento INICIAL, contigua,
    hasta que d cruza por primera vez la escala del sistema (~1 m). Usar una
    máscara global `d < 1` (en vez de restringir al primer cruce) incluiría
    también recaídas tardías, una vez saturada la separación caótica, que
    dependen de cuánto tiempo total se integre y contaminan la pendiente
    ajustada con puntos que ya no reflejan crecimiento exponencial.
    """
    above = np.flatnonzero(sep >= 1.0)
    idx_sat = above[0] if above.size > 0 else len(sep)

    mask = np.zeros(len(sep), dtype=bool)
    mask[:idx_sat] = True
    mask &= sep > 0
    if mask.sum() < 10:
        return None
    lnsep = np.log(sep[mask])
    t_fit = t_arr[mask]
    coeffs = np.polyfit(t_fit, lnsep, 1)
    return coeffs[0]   # λ₁


# ── Figura 1: separación del péndulo sombra ───────────────────────────────────

def plot_separation():
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#F44336", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (preset, col) in enumerate(zip(CHAOS_PRESETS, colors)):
        print(f"  Simulando preset {i+1}: {preset['name']}...")
        t_arr, sep, *_ = simulate_shadow(preset)
        lam = lyapunov_estimate(t_arr, sep)
        lbl = preset["name"]
        if lam is not None and lam > 0.05:
            lbl += f"  (λ₁ ≈ {lam:.1f} s⁻¹)"
        ax.semilogy(t_arr, np.maximum(sep, 1e-7), color=col, lw=1.5, label=lbl)

    ax.axhline(1e-3, color="gray", ls="--", lw=0.8, label=f"δθ₁ inicial = {SHADOW_DELTA} rad")
    ax.set(xlabel="Tiempo (s)", ylabel="Separación d(t)  [m]",
           title="Péndulo Doble — Separación del péndulo sombra\n"
                 r"($\delta\theta_1 = 10^{-3}$ rad, RK4, $\Delta t = 0.005$ s)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(1e-7, 3)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("separacion_sombra.png", dpi=150)
    plt.show()
    print("Figura guardada: separacion_sombra.png")


# ── Figura 2: espacio de fases del péndulo doble ─────────────────────────────

def plot_phase_space():
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Péndulo Doble — Espacio de Fases $(\\ theta_1, \\omega_1)$",
                 fontsize=13)
    gs = gridspec.GridSpec(2, 3, figure=fig)

    for i, preset in enumerate(CHAOS_PRESETS):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        print(f"  Espacio de fases preset {i+1}: {preset['name']}...")
        t_arr, sep, th1, om1, th2, om2 = simulate_shadow(preset, T=20.0)
        ax.plot(th1, om1, lw=0.3, alpha=0.7, color="#1565C0")
        ax.set(xlabel=r"$\theta_1$ (rad)", ylabel=r"$\omega_1$ (rad/s)",
               title=preset["name"])
        ax.grid(True, alpha=0.2)

    # último subplot: comparación de separaciones (resumen)
    ax = fig.add_subplot(gs[1, 2])
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#F44336", "#9C27B0"]
    for preset, col in zip(CHAOS_PRESETS, colors):
        t_arr, sep, *_ = simulate_shadow(preset, T=20.0)
        ax.semilogy(t_arr, np.maximum(sep, 1e-7), lw=1, color=col,
                    label=preset["name"])
    ax.set(xlabel="t (s)", ylabel="d(t) [m]", title="Separaciones (resumen)")
    ax.legend(fontsize=6)
    ax.grid(True, which="both", alpha=0.2)

    plt.tight_layout()
    plt.savefig("phase_space_double.png", dpi=150)
    plt.show()
    print("Figura guardada: phase_space_double.png")


# ── Figura 3: análisis de convergencia de integradores ───────────────────────

def plot_lyapunov_table():
    """Imprime tabla de exponentes de Lyapunov estimados."""
    print("\n── Exponentes de Lyapunov estimados ──")
    print(f"{'Preset':<20} {'λ₁ (s⁻¹)':>12} {'Régimen':>15}")
    print("─" * 50)
    for i, preset in enumerate(CHAOS_PRESETS):
        t_arr, sep, *_ = simulate_shadow(preset)
        lam = lyapunov_estimate(t_arr, sep)
        if lam is None or lam < 0.05:
            lam_str = "≤ 0"
            regime  = "No caótico"
        else:
            lam_str = f"{lam:.2f}"
            regime  = "Caótico"
        print(f"{preset['name']:<20} {lam_str:>12} {regime:>15}")


if __name__ == "__main__":
    print("=== Análisis de caos — Péndulo Doble ===\n")
    print("1. Generando figura de separación del péndulo sombra...")
    plot_separation()
    print("\n2. Generando espacio de fases...")
    plot_phase_space()
    print("\n3. Tabla de exponentes de Lyapunov:")
    plot_lyapunov_table()
