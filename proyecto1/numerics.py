"""
Análisis numérico comparativo de integradores para el péndulo simple.
Métodos: Euler, Euler Simpléctico, RK4, Verlet Velocidad.
"""

import numpy as np
import matplotlib.pyplot as plt


G = 9.81

# ── Integradores ──────────────────────────────────────────────────────────────

def euler(f, t0, y0, dt, steps):
    t, y = t0, y0.copy()
    traj = [y.copy()]
    ts   = [t]
    for _ in range(steps):
        y = y + dt * f(t, y)
        t += dt
        traj.append(y.copy())
        ts.append(t)
    return np.array(ts), np.array(traj)


def symplectic_euler(L, t0, theta0, omega0, dt, steps):
    """Euler simpléctico (preserva el volumen en fase para Hamiltonianos separables)."""
    t, th, om = t0, theta0, omega0
    thetas, omegas, ts = [th], [om], [t]
    for _ in range(steps):
        om = om - dt * (G / L) * np.sin(th)   # actualiza momentum primero
        th = th + dt * om
        t += dt
        thetas.append(th); omegas.append(om); ts.append(t)
    return np.array(ts), np.array(thetas), np.array(omegas)


def rk4(f, t0, y0, dt, steps):
    t, y = t0, y0.copy()
    traj = [y.copy()]
    ts   = [t]
    for _ in range(steps):
        k1 = f(t,        y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt,   y + dt   * k3)
        y  = y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        t += dt
        traj.append(y.copy())
        ts.append(t)
    return np.array(ts), np.array(traj)


def velocity_verlet(L, t0, theta0, omega0, dt, steps):
    """Velocity Verlet (método simpléctico de orden 2)."""
    t, th, om = t0, theta0, omega0
    acc = -(G / L) * np.sin(th)
    thetas, omegas, ts = [th], [om], [t]
    for _ in range(steps):
        th_new  = th + om * dt + 0.5 * acc * dt**2
        acc_new = -(G / L) * np.sin(th_new)
        om_new  = om + 0.5 * (acc + acc_new) * dt
        th, om, acc, t = th_new, om_new, acc_new, t + dt
        thetas.append(th); omegas.append(om); ts.append(t)
    return np.array(ts), np.array(thetas), np.array(omegas)


# ── Energía total ─────────────────────────────────────────────────────────────

def energy_simple(L, m, theta, omega):
    """E = (1/2)mL²ω² - mgL cos θ"""
    return 0.5 * m * L**2 * omega**2 - m * G * L * np.cos(theta)


# ── ODE del péndulo simple ────────────────────────────────────────────────────

def ode_simple(L):
    def f(t, y):
        return np.array([y[1], -(G / L) * np.sin(y[0])])
    return f


# ── Análisis de convergencia (orden del método) ───────────────────────────────

def convergence_analysis(L=1.0, theta0=np.pi/4, T=2.0):
    """
    Compara el error global de Euler y RK4 vs dt usando la solución de RK4
    con dt_ref muy pequeño como referencia.
    """
    f = ode_simple(L)
    y0 = np.array([theta0, 0.0])
    dts = [0.1, 0.05, 0.02, 0.01, 0.005]

    # solución de referencia
    dt_ref = 1e-4
    _, traj_ref = rk4(f, 0, y0, dt_ref, int(T / dt_ref))
    ref_theta = traj_ref[-1, 0]

    errors_euler, errors_rk4 = [], []
    for dt in dts:
        steps = int(T / dt)
        _, tr_e = euler(f, 0, y0, dt, steps)
        _, tr_r = rk4(f, 0, y0, dt, steps)
        errors_euler.append(abs(tr_e[-1, 0] - ref_theta))
        errors_rk4.append(abs(tr_r[-1, 0] - ref_theta))

    return dts, errors_euler, errors_rk4


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_comparison(L=1.0, theta0=np.pi/3, T=10.0, dt=0.01):
    f   = ode_simple(L)
    y0  = np.array([theta0, 0.0])
    steps = int(T / dt)

    ts_e, traj_e   = euler(f, 0, y0, dt, steps)
    ts_r, traj_r   = rk4(f, 0, y0, dt, steps)
    ts_s, th_s, om_s = symplectic_euler(L, 0, theta0, 0.0, dt, steps)
    ts_v, th_v, om_v = velocity_verlet(L,  0, theta0, 0.0, dt, steps)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Péndulo Simple — Comparación de Integradores", fontsize=14)

    # θ(t)
    ax = axes[0, 0]
    ax.plot(ts_r, traj_r[:, 0], "k-",  lw=1.5, label="RK4")
    ax.plot(ts_e, traj_e[:, 0], "r--", lw=1,   label="Euler")
    ax.plot(ts_s, th_s,         "g:",  lw=1,   label="Euler simp.")
    ax.plot(ts_v, th_v,         "b-.", lw=1,   label="Verlet")
    ax.set(xlabel="t (s)", ylabel="θ (rad)", title="Ángulo vs tiempo")
    ax.legend(fontsize=8)

    # espacio de fase
    ax = axes[0, 1]
    ax.plot(traj_r[:, 0], traj_r[:, 1], "k-", lw=0.8, label="RK4")
    ax.plot(traj_e[:, 0], traj_e[:, 1], "r--", lw=0.8, label="Euler")
    ax.plot(th_s, om_s, "g:", lw=0.8, label="Euler simp.")
    ax.set(xlabel="θ (rad)", ylabel="ω (rad/s)", title="Espacio de fase")
    ax.legend(fontsize=8)

    # conservación de energía
    m = 1.0
    E_r = energy_simple(L, m, traj_r[:, 0], traj_r[:, 1])
    E_e = energy_simple(L, m, traj_e[:, 0], traj_e[:, 1])
    E_s = energy_simple(L, m, th_s, om_s)
    E_v = energy_simple(L, m, th_v, om_v)

    ax = axes[1, 0]
    ax.plot(ts_r, E_r - E_r[0], "k-",  lw=1.5, label="RK4")
    ax.plot(ts_e, E_e - E_e[0], "r--", lw=1,   label="Euler")
    ax.plot(ts_s, E_s - E_s[0], "g:",  lw=1,   label="Euler simp.")
    ax.plot(ts_v, E_v - E_v[0], "b-.", lw=1,   label="Verlet")
    ax.set(xlabel="t (s)", ylabel="ΔE (J)", title="Deriva de energía")
    ax.legend(fontsize=8)
    ax.axhline(0, color="gray", lw=0.5)

    # convergencia
    dts, err_e, err_r = convergence_analysis(L, theta0)
    ax = axes[1, 1]
    ax.loglog(dts, err_e, "ro-", label="Euler  (O(dt¹))")
    ax.loglog(dts, err_r, "bs-", label="RK4    (O(dt⁴))")
    ref_dt = np.array(dts)
    ax.loglog(dts, 0.5 * ref_dt,    "r--", alpha=0.4, label="~dt")
    ax.loglog(dts, 0.01 * ref_dt**4, "b--", alpha=0.4, label="~dt⁴")
    ax.set(xlabel="dt (s)", ylabel="Error global |θ(T)|",
           title="Análisis de convergencia (T=2 s)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("analisis_numerico.png", dpi=150)
    plt.show()
    print("Figura guardada en analisis_numerico.png")


if __name__ == "__main__":
    plot_comparison()
