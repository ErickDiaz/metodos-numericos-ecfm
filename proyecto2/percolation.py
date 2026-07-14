"""
Percolación de sitios en una red cuadrada 2D: generación de la red, dos
algoritmos de identificación de clusters (Union-Find incremental de
Newman-Ziff, y flood-fill/BFS ingenuo desde cero), y las constantes críticas
conocidas del problema.

Referencias: Broadbent & Hammersley (1957); Newman & Ziff, Phys. Rev. Lett.
85, 4104 (2000) [algoritmo incremental]; Stauffer & Aharony, Introduction to
Percolation Theory.
"""

import numpy as np


# ── Constantes críticas conocidas (red cuadrada 2D) ─────────────────────────

P_C_SITE = 0.59274621          # Newman & Ziff (2000); sin valor analítico exacto conocido
P_C_BOND = 0.5                 # Kesten (1980), demostración rigurosa (dualidad)

BETA_EXACT = 5.0 / 36.0        # exponentes críticos exactos de percolación 2D
GAMMA_EXACT = 43.0 / 18.0
NU_EXACT = 4.0 / 3.0


# ── Union-Find (weighted, con compresión de camino) ─────────────────────────

class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra


# ── Algoritmo incremental de Newman-Ziff ─────────────────────────────────────

def newman_ziff_run(L, rng):
    """
    Un barrido completo de percolación de sitios: ocupa los L² sitios en un
    orden aleatorio, uno a la vez, actualizando el cluster más grande y la
    suma de cuadrados de tamaños de cluster con Union-Find.

    Se usan DOS estructuras Union-Find en paralelo:
      - `uf_phys`, solo con los N sitios reales, para las estadísticas de
        tamaño (largest, sumsq). Fusionar dos sitios aquí exige adyacencia
        física real.
      - `uf_span`, con dos sitios fantasma adicionales (TOP, BOTTOM)
        conectados a la fila superior/inferior, para detectar percolación
        borde-a-borde en O(1) por paso.
    Usar una sola estructura para ambas cosas es un error sutil: el nodo
    fantasma fusiona entre sí clusters que solo tocan el mismo borde pero NO
    están conectados físicamente, contaminando largest/sumsq (verificado
    contra flood-fill). La detección de percolación en sí no se ve afectada
    porque solo importa si existe un camino real que una TOP con BOTTOM.

    Retorna arreglos de tamaño N+1 (n=0..N sitios ocupados):
      largest[n]  : tamaño del cluster más grande
      sumsq[n]    : suma de tamaño² sobre TODOS los clusters (incl. el mayor)
      spanning[n] : True si existe un cluster que conecta borde superior e inferior
    """
    N = L * L
    TOP, BOTTOM = N, N + 1
    order = rng.permutation(N)

    uf_phys = UnionFind(N)
    uf_span = UnionFind(N + 2)
    uf_span.size[TOP] = 0     # sitios fantasma: no cuentan como sitios físicos
    uf_span.size[BOTTOM] = 0
    occupied = np.zeros(N, dtype=bool)

    largest = np.zeros(N + 1, dtype=np.int64)
    sumsq = np.zeros(N + 1, dtype=np.int64)
    spanning = np.zeros(N + 1, dtype=bool)

    running_sumsq = 0

    for n, site in enumerate(order, start=1):
        i, j = divmod(site, L)
        occupied[site] = True
        running_sumsq += 1  # nuevo cluster de tamaño 1

        real_neigh = []
        if i > 0 and occupied[site - L]:
            real_neigh.append(site - L)
        if i < L - 1 and occupied[site + L]:
            real_neigh.append(site + L)
        if j > 0 and occupied[site - 1]:
            real_neigh.append(site - 1)
        if j < L - 1 and occupied[site + 1]:
            real_neigh.append(site + 1)

        for nb in real_neigh:
            ra, rb = uf_phys.find(site), uf_phys.find(nb)
            if ra != rb:
                sa, sb = uf_phys.size[ra], uf_phys.size[rb]
                running_sumsq += -sa * sa - sb * sb + (sa + sb) * (sa + sb)
                uf_phys.union(ra, rb)
            if uf_span.find(site) != uf_span.find(nb):
                uf_span.union(site, nb)

        if i == 0 and uf_span.find(site) != uf_span.find(TOP):
            uf_span.union(site, TOP)
        if i == L - 1 and uf_span.find(site) != uf_span.find(BOTTOM):
            uf_span.union(site, BOTTOM)

        current_size = uf_phys.size[uf_phys.find(site)]
        largest[n] = max(largest[n - 1], current_size)
        sumsq[n] = running_sumsq
        spanning[n] = uf_span.find(TOP) == uf_span.find(BOTTOM)

    return largest, sumsq, spanning


# ── Flood-fill ingenuo (BFS) desde cero, para comparación ──────────────────

def flood_fill_labels(occupied, L):
    """
    Etiqueta clusters desde cero con BFS. Retorna (tamaño_del_mayor,
    suma_de_cuadrados_de_todos_los_clusters, hay_percolación_borde_a_borde).
    """
    visited = np.zeros(L * L, dtype=bool)
    largest = 0
    sumsq = 0
    spans = False

    for start in range(L * L):
        if not occupied[start] or visited[start]:
            continue
        stack = [start]
        visited[start] = True
        size = 0
        touches_top = touches_bottom = False
        while stack:
            site = stack.pop()
            size += 1
            i, j = divmod(site, L)
            touches_top |= (i == 0)
            touches_bottom |= (i == L - 1)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < L and 0 <= nj < L:
                    nb = ni * L + nj
                    if occupied[nb] and not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
        largest = max(largest, size)
        sumsq += size * size
        spans |= (touches_top and touches_bottom)

    return largest, sumsq, spans


def random_lattice(L, p, rng):
    return rng.random(L * L) < p


if __name__ == "__main__":
    # Sanity check: en p=p_c la probabilidad de percolación (para L moderado)
    # debe rondar ~0.5-0.7, y ser ~0 muy por debajo de p_c, ~1 muy por encima.
    rng = np.random.default_rng(0)
    L = 64
    N = L * L
    for p_test in (0.4, P_C_SITE, 0.7):
        n_target = int(round(p_test * N))
        spans = [newman_ziff_run(L, np.random.default_rng(seed))[2][n_target]
                 for seed in range(30)]
        print(f"p={p_test:.4f}: P(percolación) = {np.mean(spans):.2f}")
