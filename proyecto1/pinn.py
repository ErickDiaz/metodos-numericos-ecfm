"""
Physics-Informed Neural Network (PINN) para el péndulo simple.

La red aprende θ(t) minimizando:
  L = L_datos  +  λ · L_física
donde L_física penaliza la violación de la ODE: θ'' + (g/L) sin θ = 0.

Dependencias: numpy, scipy (minimización L-BFGS-B manual con autograd).
Se implementa con numpy puro + diferenciación automática por diferencias
finitas para no requerir PyTorch/JAX.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

G  = 9.81
L  = 1.0


# ── Red neuronal pequeña (numpy puro) ────────────────────────────────────────

def sigmoid(x):
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def tanh(x):
    return np.tanh(x)


class PINN:
    """
    Arquitectura: 1 → 32 → 32 → 1  con activación tanh.
    Parámetros empaquetados en un vector 1-D para scipy.optimize.
    """
    def __init__(self, hidden=32):
        self.hidden = hidden
        self.shapes = [
            (hidden, 1), (hidden,),    # W1, b1
            (hidden, hidden), (hidden,), # W2, b2
            (1, hidden), (1,),         # W3, b3
        ]
        rng = np.random.default_rng(42)
        self._params = np.concatenate([
            (rng.standard_normal(s) * np.sqrt(2 / (s[-1] if len(s)==2 else 1))).ravel()
            for s in self.shapes
        ])

    # ── empaquetado / desempaquetado ──────────────────────────────────────

    def _unpack(self, p):
        idx, layers = 0, []
        for s in self.shapes:
            n = int(np.prod(s))
            layers.append(p[idx:idx+n].reshape(s))
            idx += n
        return layers

    # ── forward pass ─────────────────────────────────────────────────────

    def forward(self, t, p=None):
        if p is None:
            p = self._params
        W1, b1, W2, b2, W3, b3 = self._unpack(p)
        x = tanh(W1 @ t.reshape(1, -1) + b1[:, None])   # (hidden, N)
        x = tanh(W2 @ x + b2[:, None])
        x = W3 @ x + b3[:, None]                          # (1, N)
        return x.ravel()

    # ── derivadas numéricas (diferencias centradas) ───────────────────────

    def _deriv(self, t, p, order=1, h=1e-4):
        if order == 1:
            return (self.forward(t + h, p) - self.forward(t - h, p)) / (2 * h)
        # segunda derivada
        return (self.forward(t + h, p) - 2*self.forward(t, p) + self.forward(t - h, p)) / h**2

    # ── pérdida ───────────────────────────────────────────────────────────

    def loss(self, p, t_data, theta_data, t_phys, lam=1.0):
        # pérdida de datos
        pred_data = self.forward(t_data, p)
        l_data    = np.mean((pred_data - theta_data)**2)

        # pérdida física: θ'' + (g/L) sin θ = 0
        theta_phys  = self.forward(t_phys, p)
        theta_pp    = self._deriv(t_phys, p, order=2)
        residual    = theta_pp + (G / L) * np.sin(theta_phys)
        l_phys      = np.mean(residual**2)

        return l_data + lam * l_phys

    # ── gradiente por diferencias finitas (param) ─────────────────────────

    def grad_loss(self, p, t_data, theta_data, t_phys, lam=1.0, eps=1e-5):
        g  = np.zeros_like(p)
        L0 = self.loss(p, t_data, theta_data, t_phys, lam)
        for i in range(len(p)):
            p[i] += eps
            g[i]  = (self.loss(p, t_data, theta_data, t_phys, lam) - L0) / eps
            p[i] -= eps
        return g

    # ── entrenamiento ─────────────────────────────────────────────────────

    def train(self, t_data, theta_data, t_phys, lam=1.0, maxiter=500):
        history = []

        def obj_and_grad(p):
            v = self.loss(p, t_data, theta_data, t_phys, lam)
            g = self.grad_loss(p, t_data, theta_data, t_phys, lam)
            history.append(v)
            return v, g

        res = minimize(
            obj_and_grad,
            self._params.copy(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
        )
        self._params = res.x
        return history


# ── Generador de datos de entrenamiento (RK4 como "verdad") ──────────────────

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

def run_demo(theta0=np.pi/4, T=5.0, n_data=20, lam=1.0, maxiter=300):
    print("Generando solución de referencia (RK4)...")
    ts_ref, theta_ref = rk4_reference(theta0, 0.0, T, dt=0.01)

    # muestras de entrenamiento (escasas, con ruido pequeño)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(ts_ref), n_data, replace=False)
    idx.sort()
    t_data     = ts_ref[idx]
    theta_data = theta_ref[idx] + rng.normal(0, 0.01, n_data)

    # puntos de colocación para la física
    t_phys = np.linspace(0, T, 200)

    print(f"Entrenando PINN  (λ={lam}, iteraciones≤{maxiter})...")
    net = PINN(hidden=32)
    history = net.train(t_data, theta_data, t_phys, lam=lam, maxiter=maxiter)

    t_eval  = np.linspace(0, T, 300)
    pred    = net.forward(t_eval)

    # ── interpola ref en t_eval ──
    theta_interp = np.interp(t_eval, ts_ref, theta_ref)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("PINN — Péndulo Simple", fontsize=13)

    ax = axes[0]
    ax.plot(ts_ref, theta_ref, "k-", lw=1.5, label="RK4 (ref)")
    ax.plot(t_eval, pred,      "b-", lw=1.5, label="PINN")
    ax.scatter(t_data, theta_data, color="red", s=25, zorder=5, label="Datos (ruidosos)")
    ax.set(xlabel="t (s)", ylabel="θ (rad)", title="Predicción PINN vs RK4")
    ax.legend()

    ax = axes[1]
    ax.semilogy(history, "m-", lw=1)
    ax.set(xlabel="Iteración", ylabel="Pérdida (log)", title="Curva de entrenamiento")

    plt.tight_layout()
    plt.savefig("pinn_resultado.png", dpi=150)
    plt.show()

    rmse = np.sqrt(np.mean((pred - theta_interp)**2))
    print(f"RMSE PINN vs RK4: {rmse:.5f} rad")
    print("Figura guardada en pinn_resultado.png")


if __name__ == "__main__":
    run_demo()
