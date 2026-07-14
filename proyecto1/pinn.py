"""
Physics-Informed Neural Network (PINN) para el péndulo simple.

La red aprende θ(t) minimizando:
  L = L_datos  +  λ · L_física
donde L_física penaliza la violación de la ODE: θ'' + (g/L) sin θ = 0.

Gradiente calculado por backpropagación analítica — exacto en punto flotante
y O(4 forward passes) por evaluación, sin importar el número de parámetros.
Las derivadas temporales (θ'') se aproximan con diferencias centradas en t.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

G = 9.81
L = 1.0


class PINN:
    """
    Arquitectura: 1 → 32 → 32 → 1  con activación tanh.
    Parámetros empaquetados en un vector 1-D para scipy.optimize.
    """

    def __init__(self, hidden=32):
        self.hidden = hidden
        self.shapes = [
            (hidden, 1),      (hidden,),       # W1, b1
            (hidden, hidden), (hidden,),        # W2, b2
            (1, hidden),      (1,),             # W3, b3
        ]
        # fan_in de cada capa (None para los biases, inicializados en cero)
        fan_ins = [1, None, hidden, None, hidden, None]
        rng = np.random.default_rng(42)
        parts = []
        for s, fan_in in zip(self.shapes, fan_ins):
            if fan_in is None:
                parts.append(np.zeros(s).ravel())
            else:
                parts.append((rng.standard_normal(s) * np.sqrt(2.0 / fan_in)).ravel())
        self._params = np.concatenate(parts)

    # ── empaquetado / desempaquetado ──────────────────────────────────────

    def _unpack(self, p):
        idx, layers = 0, []
        for s in self.shapes:
            n = int(np.prod(s))
            layers.append(p[idx:idx + n].reshape(s))
            idx += n
        return layers

    # ── forward pass con caché para backprop ─────────────────────────────

    def _forward(self, t, p):
        """Devuelve (salida, caché) donde caché = (t_in, a1, a2)."""
        W1, b1, W2, b2, W3, b3 = self._unpack(p)
        t_in = t.reshape(1, -1)                         # (1, N)
        a1   = np.tanh(W1 @ t_in + b1[:, None])         # (h, N)
        a2   = np.tanh(W2 @ a1   + b2[:, None])         # (h, N)
        out  = (W3 @ a2 + b3[:, None]).ravel()           # (N,)
        return out, (t_in, a1, a2)

    def forward(self, t, p=None):
        if p is None:
            p = self._params
        out, _ = self._forward(t, p)
        return out

    # ── backpropagación analítica ─────────────────────────────────────────

    def _backward(self, grad_out, cache, p):
        """
        Dado ∂L/∂out (shape N), devuelve ∂L/∂p (shape n_params).
        O(4·N·hidden²) — independiente de n_params.
        """
        W1, b1, W2, b2, W3, b3 = self._unpack(p)
        t_in, a1, a2 = cache

        d = grad_out.reshape(1, -1)          # (1, N)

        dW3 = d @ a2.T                       # (1, h)
        db3 = d.sum(axis=1)                  # (1,)

        d = (W3.T @ d) * (1.0 - a2**2)      # (h, N)  — tanh'(z) = 1 - tanh²(z)
        dW2 = d @ a1.T                       # (h, h)
        db2 = d.sum(axis=1)                  # (h,)

        d = (W2.T @ d) * (1.0 - a1**2)      # (h, N)
        dW1 = d @ t_in.T                     # (h, 1)
        db1 = d.sum(axis=1)                  # (h,)

        return np.concatenate([dW1.ravel(), db1,
                                dW2.ravel(), db2,
                                dW3.ravel(), db3])

    # ── pérdida + gradiente analítico ─────────────────────────────────────

    def loss_and_grad(self, p, t_data, theta_data, t_phys, lam=1.0, h=1e-4):
        N_d = len(t_data)
        N_c = len(t_phys)

        # ── pérdida de datos ──────────────────────────────────────────────
        pred, cache_d = self._forward(t_data, p)
        err    = pred - theta_data
        l_data = np.mean(err**2)
        g_data = self._backward((2.0 / N_d) * err, cache_d, p)

        # ── pérdida física: residuo = θ''(t) + (g/L)·sin θ(t) ───────────
        th_0, c_0 = self._forward(t_phys,     p)
        th_p, c_p = self._forward(t_phys + h, p)
        th_m, c_m = self._forward(t_phys - h, p)

        th_pp    = (th_p - 2.0*th_0 + th_m) / h**2
        residual = th_pp + (G / L) * np.sin(th_0)
        l_phys   = np.mean(residual**2)

        # ∂L_phys/∂residual_j = 2/N · residual_j
        dr = (2.0 / N_c) * residual

        # gradiente a través de la segunda derivada numérica
        coeff   = dr / h**2
        g_phys  = (self._backward( coeff,      c_p, p)
                 + self._backward(-2.0 * coeff, c_0, p)
                 + self._backward( coeff,      c_m, p))

        # gradiente a través del término (g/L)·sin θ(t)
        g_phys += self._backward(dr * (G / L) * np.cos(th_0), c_0, p)

        return l_data + lam * l_phys, g_data + lam * g_phys

    # ── entrenamiento en dos fases ────────────────────────────────────────

    def train(self, t_data, theta_data, t_phys, lam=1.0, maxiter=500):
        """
        Fase 1 (mitad de iteraciones): ajuste solo de datos (λ=0).
          → evita que la física domine desde una inicialización aleatoria.
        Fase 2 (resto): pérdida completa con restricción física (λ=lam).
        """
        history = []
        p0 = self._params.copy()
        opts = {"ftol": 1e-14, "gtol": 1e-8}

        # Fase 1 — solo datos
        n1 = maxiter // 2
        def _obj_data(p):
            v, g = self.loss_and_grad(p, t_data, theta_data, t_phys, lam=0.0)
            history.append(float(v))
            return v, g

        res1 = minimize(_obj_data, p0, method="L-BFGS-B", jac=True,
                        options={**opts, "maxiter": n1})
        print(f"  Fase 1 terminada — loss={res1.fun:.6f}  msg: {res1.message}")

        # Fase 2 — pérdida completa
        def _obj_full(p):
            v, g = self.loss_and_grad(p, t_data, theta_data, t_phys, lam=lam)
            history.append(float(v))
            return v, g

        res2 = minimize(_obj_full, res1.x, method="L-BFGS-B", jac=True,
                        options={**opts, "maxiter": maxiter - n1})
        print(f"  Fase 2 terminada — loss={res2.fun:.6f}  msg: {res2.message}")

        self._params = res2.x
        return history


# ── Generador de referencia (RK4) ─────────────────────────────────────────────

def rk4_reference(theta0, omega0, T, dt):
    def f(t, y):
        return np.array([y[1], -(G / L) * np.sin(y[0])])

    steps = int(T / dt)
    t, y = 0.0, np.array([theta0, omega0])
    ts = [t]; thetas = [y[0]]
    for _ in range(steps):
        k1 = f(t,        y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt,   y + dt   * k3)
        y  = y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        t += dt
        ts.append(t); thetas.append(y[0])
    return np.array(ts), np.array(thetas)


# ── Demo ──────────────────────────────────────────────────────────────────────

def run_demo(theta0=np.pi/4, T=5.0, n_data=20, lam=1.0, maxiter=6000):
    print("Generando solución de referencia (RK4)...")
    ts_ref, theta_ref = rk4_reference(theta0, 0.0, T, dt=0.01)

    rng = np.random.default_rng(7)
    # t=0 siempre incluido — ancla la condición inicial
    interior = rng.choice(len(ts_ref) - 1, n_data - 1, replace=False) + 1
    idx = np.sort(np.concatenate([[0], interior]))
    t_data     = ts_ref[idx]
    theta_data = theta_ref[idx] + rng.normal(0, 0.01, n_data)
    theta_data[0] = theta_ref[0]   # condición inicial sin ruido

    t_phys = np.linspace(0, T, 200)

    print(f"Entrenando PINN  (λ={lam}, iteraciones≤{maxiter}, backprop analítico)...")
    net = PINN(hidden=32)
    history = net.train(t_data, theta_data, t_phys, lam=lam, maxiter=maxiter)

    t_eval       = np.linspace(0, T, 300)
    pred         = net.forward(t_eval)
    theta_interp = np.interp(t_eval, ts_ref, theta_ref)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("PINN — Péndulo Simple (backprop analítico)", fontsize=13)

    ax = axes[0]
    ax.plot(ts_ref, theta_ref, "k-",  lw=1.5, label="RK4 (ref)")
    ax.plot(t_eval, pred,      "b-",  lw=1.5, label="PINN")
    ax.scatter(t_data, theta_data, color="red", s=25, zorder=5,
               label="Datos (ruidosos)")
    ax.set(xlabel="t (s)", ylabel="θ (rad)", title="Predicción PINN vs RK4")
    ax.legend()

    ax = axes[1]
    ax.semilogy(history, "m-", lw=1)
    ax.set(xlabel="Iteración", ylabel="Pérdida (log)",
           title="Curva de entrenamiento")

    plt.tight_layout()
    plt.savefig("pinn_resultado.png", dpi=150)
    plt.show()

    rmse = np.sqrt(np.mean((pred - theta_interp)**2))
    print(f"RMSE PINN vs RK4: {rmse:.5f} rad")
    print("Figura guardada en pinn_resultado.png")


if __name__ == "__main__":
    run_demo()
