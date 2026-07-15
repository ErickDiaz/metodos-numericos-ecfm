"""
Núcleo de simulación del modelo de Ising 2D: H = -J Σ_<ij> s_i s_j - h Σ_i s_i.
Métodos: Metropolis (actualización tipo tablero de ajedrez, vectorizada) y
algoritmo de cluster de Wolff.
"""

import numpy as np


# ── Lattice y energía ────────────────────────────────────────────────────────

def init_lattice(L, rng, cold_start=False):
    """Lattice L×L con espines ±1. cold_start=True inicia todo alineado (T bajas)."""
    if cold_start:
        return np.ones((L, L), dtype=np.int8)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))


def total_energy(spins, J=1.0, h=0.0):
    """Energía total sumando cada enlace una sola vez (vecino derecho + abajo)."""
    right = np.roll(spins, -1, axis=1)
    down  = np.roll(spins, -1, axis=0)
    bond_energy = -J * np.sum(spins * (right + down))
    field_energy = -h * np.sum(spins)
    return bond_energy + field_energy


def magnetization(spins):
    """Magnetización total (no normalizada)."""
    return np.sum(spins, dtype=np.int64)


def neighbor_sum(spins):
    """Suma de los 4 vecinos de cada sitio (con frontera periódica)."""
    return (np.roll(spins, 1, axis=0) + np.roll(spins, -1, axis=0)
            + np.roll(spins, 1, axis=1) + np.roll(spins, -1, axis=1))


# ── Metropolis (checkerboard vectorizado) ───────────────────────────────────

_CHECKERBOARD_CACHE = {}


def _checkerboard_masks(L):
    if L not in _CHECKERBOARD_CACHE:
        i, j = np.indices((L, L))
        parity = (i + j) % 2
        _CHECKERBOARD_CACHE[L] = (parity == 0, parity == 1)
    return _CHECKERBOARD_CACHE[L]


def metropolis_sweep(spins, T, J=1.0, h=0.0, rng=None):
    """
    Un barrido de Metropolis (cada espín intenta voltearse en promedio una vez).

    Los sitios se dividen en dos sublattices tipo tablero de ajedrez: todos los
    vecinos de un color pertenecen al otro color, así que ΔE de todos los
    sitios del mismo color puede calcularse simultáneamente con la
    configuración fija del color opuesto, y el volteo puede vectorizarse.
    """
    L = spins.shape[0]
    mask_a, mask_b = _checkerboard_masks(L)
    for mask in (mask_a, mask_b):
        nn = neighbor_sum(spins)
        dE = 2.0 * spins * (J * nn + h)
        accept = (dE <= 0) | (rng.random(spins.shape) < np.exp(-dE / T))
        flip = mask & accept
        spins[flip] *= -1
    return spins


def run_metropolis(L, T, n_sweeps, n_therm, J=1.0, h=0.0, seed=None):
    """
    Corre Metropolis: n_therm barridos de termalización (descartados) y luego
    n_sweeps barridos midiendo energía y magnetización por espín.

    Retorna (E, M): arreglos de tamaño n_sweeps con E/N y M/N por barrido.
    """
    rng = np.random.default_rng(seed)
    spins = init_lattice(L, rng)
    N = L * L

    for _ in range(n_therm):
        metropolis_sweep(spins, T, J, h, rng)

    E = np.empty(n_sweeps)
    M = np.empty(n_sweeps)
    for k in range(n_sweeps):
        metropolis_sweep(spins, T, J, h, rng)
        E[k] = total_energy(spins, J, h) / N
        M[k] = magnetization(spins) / N
    return E, M


# ── Wolff (algoritmo de cluster) ─────────────────────────────────────────────

def wolff_step(spins, T, J=1.0, rng=None):
    """
    Un paso de Wolff: crece un cluster de espines alineados a partir de una
    semilla aleatoria (probabilidad de agregar vecino P_add = 1 - exp(-2J/T))
    y lo voltea completo. Retorna el tamaño del cluster volteado.
    """
    L = spins.shape[0]
    p_add = 1.0 - np.exp(-2.0 * J / T)

    i0, j0 = rng.integers(0, L), rng.integers(0, L)
    seed_spin = spins[i0, j0]

    in_cluster = np.zeros((L, L), dtype=bool)
    in_cluster[i0, j0] = True
    stack = [(i0, j0)]

    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = (i + di) % L, (j + dj) % L
            if not in_cluster[ni, nj] and spins[ni, nj] == seed_spin:
                if rng.random() < p_add:
                    in_cluster[ni, nj] = True
                    stack.append((ni, nj))

    spins[in_cluster] *= -1
    return int(in_cluster.sum())


def run_wolff(L, T, n_steps, n_therm, J=1.0, seed=None):
    """
    Corre n_therm pasos de Wolff de termalización y luego n_steps pasos
    midiendo energía y magnetización por espín tras cada cluster flip.

    Retorna (E, M, cluster_sizes) donde cluster_sizes/N indica cuántos
    "equivalentes de barrido" representa cada paso (para comparar con
    Metropolis en la misma unidad de tiempo de simulación).
    """
    rng = np.random.default_rng(seed)
    spins = init_lattice(L, rng)
    N = L * L

    for _ in range(n_therm):
        wolff_step(spins, T, J, rng)

    E = np.empty(n_steps)
    M = np.empty(n_steps)
    cluster_sizes = np.empty(n_steps)
    for k in range(n_steps):
        cluster_sizes[k] = wolff_step(spins, T, J, rng)
        E[k] = total_energy(spins, J) / N
        M[k] = magnetization(spins) / N
    return E, M, cluster_sizes


# ── Temperatura crítica exacta (Onsager, 1944) ──────────────────────────────

T_C_ONSAGER = 2.0 / np.log(1.0 + np.sqrt(2.0))  # ≈ 2.269185 (J = k_B = 1)


if __name__ == "__main__":
    # Sanity check rápido: magnetización debe -> ±1 a T baja y -> 0 a T alta.
    E_low, M_low   = run_metropolis(L=16, T=1.0, n_sweeps=500, n_therm=500, seed=0)
    E_high, M_high = run_metropolis(L=16, T=10.0, n_sweeps=500, n_therm=500, seed=0)
    print(f"T=1.0  (ordenado):    <|M|> = {np.mean(np.abs(M_low)):.3f}, <E> = {np.mean(E_low):.3f}")
    print(f"T=10.0 (desordenado): <|M|> = {np.mean(np.abs(M_high)):.3f}, <E> = {np.mean(E_high):.3f}")
    print(f"T_c (Onsager) = {T_C_ONSAGER:.6f}")
