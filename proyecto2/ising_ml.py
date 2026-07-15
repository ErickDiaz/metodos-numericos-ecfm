"""
Clasificación de fase del modelo de Ising 2D mediante una red neuronal
(Carrasquilla & Melko, 2017), sin conocer T_c de antemano.

Se entrena un MLP de una capa oculta (backprop manual, optimizado con
scipy.optimize L-BFGS-B, mismo estilo que pinn.py de proyecto1) sobre
configuraciones de espín crudas muestreadas por Metropolis a distintas
temperaturas, excluyendo del entrenamiento una ventana alrededor de T_c para
evaluar si la red generaliza correctamente en la región crítica.

Adicionalmente se implementa el "esquema de confusión" de
Van Nieuwenburg, Liu & Huber (2017): se entrena un clasificador para cada
posible temperatura de corte T_label (ignorando la física real) y se mide su
precisión de prueba; el pico de precisión ubica T_c sin haberla usado nunca
como entrada.
"""

import numpy as np
from scipy.optimize import minimize

from ising import init_lattice, metropolis_sweep, T_C_ONSAGER


# ── Muestreo de configuraciones de Monte Carlo ──────────────────────────────

def sample_configs(L, T, n_samples, n_therm, sample_every=10, seed=None):
    """
    Termaliza y luego muestrea n_samples configuraciones de espín,
    tomando una cada `sample_every` barridos de Metropolis para reducir la
    autocorrelación entre muestras consecutivas.
    """
    rng = np.random.default_rng(seed)
    spins = init_lattice(L, rng)

    for _ in range(n_therm):
        metropolis_sweep(spins, T, rng=rng)

    configs = np.empty((n_samples, L, L), dtype=np.float64)
    for k in range(n_samples):
        for _ in range(sample_every):
            metropolis_sweep(spins, T, rng=rng)
        configs[k] = spins
    return configs


def generate_dataset(L, Ts, n_per_T, n_therm=300, sample_every=10, seed=0):
    """
    Genera el dataset etiquetado: para cada T en Ts, n_per_T configuraciones
    y su etiqueta física (1 = ordenado, T < T_c; 0 = desordenado, T > T_c).

    Retorna (X, y, T_of_sample) con X de forma (n_total, L*L).
    """
    all_configs, all_T = [], []
    for i, T in enumerate(Ts):
        configs = sample_configs(L, T, n_per_T, n_therm, sample_every, seed=seed + i)
        all_configs.append(configs.reshape(n_per_T, L * L))
        all_T.append(np.full(n_per_T, T))

    X = np.concatenate(all_configs, axis=0)
    T_of_sample = np.concatenate(all_T, axis=0)
    y = (T_of_sample < T_C_ONSAGER).astype(np.float64)
    return X, y, T_of_sample


# ── MLP de una capa oculta (backprop manual) ────────────────────────────────

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _pack(W1, b1, W2, b2):
    return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])


def _unpack(theta, d, h):
    i = 0
    W1 = theta[i:i + d * h].reshape(d, h); i += d * h
    b1 = theta[i:i + h]; i += h
    W2 = theta[i:i + h].reshape(h, 1); i += h
    b2 = theta[i:i + 1]
    return W1, b1, W2, b2


def _init_params(d, h, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1.0 / np.sqrt(d), size=(d, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0, 1.0 / np.sqrt(h), size=(h, 1))
    b2 = np.zeros(1)
    return _pack(W1, b1, W2, b2)


def _forward(theta, X, d, h):
    W1, b1, W2, b2 = _unpack(theta, d, h)
    z1 = X @ W1 + b1
    a1 = np.tanh(z1)
    z2 = a1 @ W2 + b2
    p = _sigmoid(z2).ravel()
    return p, a1


def _cost_and_grad(theta, X, y, d, h, lam=1e-3):
    """Costo de entropía cruzada binaria + regularización L2, con gradiente exacto."""
    N = X.shape[0]
    W1, b1, W2, b2 = _unpack(theta, d, h)
    p, a1 = _forward(theta, X, d, h)

    eps = 1e-12
    cost = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    cost += 0.5 * lam * (np.sum(W1 ** 2) + np.sum(W2 ** 2)) / N

    dz2 = (p - y).reshape(-1, 1) / N
    dW2 = a1.T @ dz2 + lam * W2 / N
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T
    dz1 = da1 * (1.0 - a1 ** 2)
    dW1 = X.T @ dz1 + lam * W1 / N
    db1 = dz1.sum(axis=0)

    grad = _pack(dW1, db1, dW2, db2)
    return cost, grad


def train_mlp(X, y, hidden=100, lam=1e-3, seed=0, maxiter=500):
    """Entrena el MLP con L-BFGS-B. Retorna el vector de parámetros óptimo theta."""
    d = X.shape[1]
    theta0 = _init_params(d, hidden, seed=seed)
    result = minimize(
        _cost_and_grad, theta0, args=(X, y, d, hidden, lam),
        jac=True, method="L-BFGS-B", options={"maxiter": maxiter},
    )
    return result.x, d, hidden


def predict_prob(theta, X, d, h):
    p, _ = _forward(theta, X, d, h)
    return p


# ── Entrenamiento excluyendo una ventana alrededor de T_c ──────────────────

def train_test_split_by_temperature(X, y, T_of_sample, Ts_test_only, seed=0):
    """
    Divide el dataset en entrenamiento (T fuera de Ts_test_only) y prueba
    (todas las T). Ts_test_only es la ventana crítica que se le oculta a la
    red durante el entrenamiento, siguiendo Carrasquilla & Melko (2017).
    """
    mask_excluded = np.isin(T_of_sample, Ts_test_only)
    X_train, y_train = X[~mask_excluded], y[~mask_excluded]
    return X_train, y_train


def crossing_temperature(Ts, mean_prob):
    """Interpola linealmente la T donde <p(ordenado)> cruza 0.5."""
    idx = np.argmin(np.abs(mean_prob - 0.5))
    lo = max(idx - 1, 0)
    hi = min(idx + 1, len(Ts) - 1)
    if mean_prob[lo] == mean_prob[hi]:
        return Ts[idx]
    frac = (0.5 - mean_prob[lo]) / (mean_prob[hi] - mean_prob[lo])
    return Ts[lo] + frac * (Ts[hi] - Ts[lo])


def run_classifier_scan(L, Ts, n_per_T=100, window=0.15, hidden=100, seed=0):
    """
    Entrena el MLP para un tamaño de red L, ocultando la ventana crítica
    |T - T_c| < window durante el entrenamiento, y evalúa <p(ordenado)>(T)
    sobre todas las T (incluida la ventana oculta).
    """
    X, y, T_of_sample = generate_dataset(L, Ts, n_per_T, seed=seed)
    Ts_hidden = Ts[np.abs(Ts - T_C_ONSAGER) < window]

    X_train, y_train = train_test_split_by_temperature(X, y, T_of_sample, Ts_hidden)
    theta, d, h = train_mlp(X_train, y_train, hidden=hidden, seed=seed)

    mean_prob = np.array([
        predict_prob(theta, X[T_of_sample == T], d, h).mean() for T in Ts
    ])
    T_cross = crossing_temperature(Ts, mean_prob)
    return mean_prob, T_cross, Ts_hidden


# ── Esquema de confusión (Van Nieuwenburg, Liu & Huber, 2017) ──────────────

def _train_logreg(X, y, lam=1e-3, maxiter=200):
    """Regresión logística simple (MLP sin capa oculta) vía L-BFGS-B."""
    d = X.shape[1]
    w0 = np.zeros(d + 1)

    def cost_and_grad(w):
        N = X.shape[0]
        z = X @ w[:-1] + w[-1]
        p = _sigmoid(z)
        eps = 1e-12
        cost = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        cost += 0.5 * lam * np.sum(w[:-1] ** 2) / N
        dz = (p - y) / N
        dw = X.T @ dz + lam * w[:-1] / N
        db = dz.sum()
        return cost, np.append(dw, db)

    result = minimize(cost_and_grad, w0, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter})
    return result.x


def _logreg_accuracy(w, X, y):
    p = _sigmoid(X @ w[:-1] + w[-1])
    return np.mean((p > 0.5) == (y > 0.5))


def confusion_scheme(L, Ts, Ts_label, n_per_T=100, test_fraction=0.3, seed=0):
    """
    Para cada temperatura candidata T_label en Ts_label, etiqueta TODO el
    dataset únicamente por el criterio arbitrario T < T_label (ignorando la
    física real), entrena un clasificador lineal simple y mide su precisión
    en un conjunto de prueba separado, bajo la MISMA regla arbitraria.

    Como T_label lejos de T_c produce una partición muy desbalanceada (casi
    todas las muestras caen en una sola clase), la precisión cruda ya es alta
    ahí por pura trivialidad (predecir siempre la clase mayoritaria). Se
    reporta también la precisión menos esa línea base trivial
    (`accuracy_over_baseline`): el pico de esta cantidad, no de la precisión
    cruda, es el que ubica T_c sin haberla usado como entrada del algoritmo
    (Van Nieuwenburg, Liu & Huber, 2017).
    """
    all_configs, all_T = [], []
    for i, T in enumerate(Ts):
        configs = sample_configs(L, T, n_per_T, n_therm=300, seed=seed + i)
        all_configs.append(configs.reshape(n_per_T, L * L))
        all_T.append(np.full(n_per_T, T))
    X = np.concatenate(all_configs, axis=0)
    T_of_sample = np.concatenate(all_T, axis=0)

    rng = np.random.default_rng(seed + 999)
    n = X.shape[0]
    perm = rng.permutation(n)
    n_test = int(test_fraction * n)
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    accuracies = np.empty(len(Ts_label))
    baselines = np.empty(len(Ts_label))
    for j, T_label in enumerate(Ts_label):
        y_all = (T_of_sample < T_label).astype(np.float64)
        w = _train_logreg(X[train_idx], y_all[train_idx])
        accuracies[j] = _logreg_accuracy(w, X[test_idx], y_all[test_idx])
        y_test = y_all[test_idx]
        baselines[j] = max(y_test.mean(), 1.0 - y_test.mean())

    return accuracies, baselines


def confusion_scheme_averaged(L, Ts, Ts_label, n_per_T=100, n_seeds=5, seed0=0):
    """
    Promedia accuracy_over_baseline de `confusion_scheme` sobre n_seeds
    realizaciones independientes (Monte Carlo + partición train/test).

    Un solo seed puede mostrar un artefacto de borde espurio (T_label cerca
    de los extremos del rango, donde una clase tiene muy pocas muestras y la
    línea base trivial es ruidosa); promediar varias realizaciones
    independientes suprime ese ruido y deja un único pico robusto en T_c.
    """
    curves = []
    for k in range(n_seeds):
        acc, base = confusion_scheme(L, Ts, Ts_label, n_per_T=n_per_T, seed=seed0 + k)
        curves.append(acc - base)
    curves = np.array(curves)
    return curves.mean(axis=0), curves.std(axis=0) / np.sqrt(n_seeds)


# ── Gráfica ─────────────────────────────────────────────────────────────────

def plot_ml_classifier(Ts, probs_by_L, crossings_by_L, Ts_label, acc_mean, acc_err,
                        filename="ml_phase_classifier.png"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Modelo de Ising 2D — Clasificación de fase con red neuronal", fontsize=14)

    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(probs_by_L)))
    for (L, probs), c in zip(probs_by_L.items(), colors):
        ax.plot(Ts, probs, "o-", ms=4, lw=1, color=c,
                label=fr"L={L} ($T_c$ est. = {crossings_by_L[L]:.3f})")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1, label=r"$T_c$ (Onsager)")
    ax.set(xlabel="T", ylabel=r"$\langle p_\theta(\mathrm{ordenado})\rangle$",
           title="Salida del clasificador (MLP) vs. temperatura")
    ax.legend(fontsize=8)

    ax = axes[1]
    peak_idx = np.argmax(acc_mean)
    ax.errorbar(Ts_label, acc_mean, yerr=acc_err, fmt="o-", ms=4, lw=1, color="C3",
                label="promedio de 5 realizaciones")
    ax.axvline(T_C_ONSAGER, color="k", ls="--", lw=1, label=r"$T_c$ (Onsager)")
    ax.axvline(Ts_label[peak_idx], color="C3", ls=":", lw=1.5,
               label=fr"pico en $T_{{\rm label}}={Ts_label[peak_idx]:.3f}$")
    ax.set(xlabel=r"$T_{\rm label}$", ylabel="precisión $-$ línea base trivial",
           title="Esquema de confusión (sin conocer $T_c$)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Figura guardada en {filename}")


if __name__ == "__main__":
    Ls = [16, 24, 32]
    Ts = np.linspace(1.6, 3.0, 15)

    print(f"T_c (Onsager) = {T_C_ONSAGER:.4f}\n")
    probs_by_L, crossings_by_L = {}, {}
    for L in Ls:
        mean_prob, T_cross, Ts_hidden = run_classifier_scan(L, Ts, n_per_T=80, seed=L)
        probs_by_L[L] = mean_prob
        crossings_by_L[L] = T_cross
        print(f"L={L:3d}  T_c estimada (cruce p=0.5) = {T_cross:.4f}  "
              f"(ventana oculta: {Ts_hidden.min():.2f}-{Ts_hidden.max():.2f})")

    Ts_label = np.linspace(1.8, 2.8, 21)
    acc_mean, acc_err = confusion_scheme_averaged(24, Ts, Ts_label, n_per_T=80, n_seeds=5, seed0=1)
    peak_T = Ts_label[np.argmax(acc_mean)]
    print(f"\nEsquema de confusión (L=24, promedio de 5 realizaciones): "
          f"pico en T_label = {peak_T:.4f} (T_c Onsager = {T_C_ONSAGER:.4f})")

    plot_ml_classifier(Ts, probs_by_L, crossings_by_L, Ts_label, acc_mean, acc_err)
