"""
Profiler: clase para medir tiempo de ejecución y memoria RAM.
Métodos Numéricos Avanzados - ECFM
"""

import time
import tracemalloc
import statistics
import matplotlib.pyplot as plt


class Profiler:
    """
    Mide tiempo de ejecución y uso de RAM para una función dada
    en función de distintos valores de entrada n.
    """

    def __init__(self, func, label: str = ""):
        """
        Parameters
        ----------
        func  : callable  – función a evaluar; recibe un argumento n.
        label : str       – nombre descriptivo del algoritmo (para gráficas).
        """
        self.func = func
        self.label = label or func.__name__
        self.ns: list = []
        self.times: list = []       # tiempo medio por n (segundos)
        self.times_std: list = []   # desviación estándar del tiempo
        self.memories: list = []    # RAM media por n (kilobytes)

    # ------------------------------------------------------------------
    # Medición individual (una sola ejecución)
    # ------------------------------------------------------------------

    def measure(self, n) -> tuple:
        """
        Ejecuta func(n) una vez.
        Devuelve (tiempo_seg, memoria_kb, resultado).
        Acumula en self.ns / self.times / self.memories.
        """
        tracemalloc.start()
        t0 = time.perf_counter()
        result = self.func(n)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        mem_kb = peak / 1024
        self.ns.append(n)
        self.times.append(elapsed)
        self.times_std.append(0.0)
        self.memories.append(mem_kb)
        return elapsed, mem_kb, result

    def measure_all(self, ns: list) -> list:
        """
        Llama a measure() para cada n en la lista (una ejecución cada uno).
        Devuelve lista de (n, tiempo, memoria, resultado).
        """
        results = []
        for n in ns:
            t, m, r = self.measure(n)
            results.append((n, t, m, r))
            print(f"  n={n:>15,}  tiempo={t:.6f}s  RAM={m:.4f} KB  resultado={r}")
        return results

    # ------------------------------------------------------------------
    # Medición repetida → tiempo medio ± desviación
    # ------------------------------------------------------------------

    def measure_repeated(self, n, runs: int = 10) -> tuple:
        """
        Ejecuta func(n) `runs` veces y almacena el tiempo medio y
        la memoria media.
        Devuelve (tiempo_medio, tiempo_std, memoria_media, resultado).
        """
        times_raw = []
        mems_raw = []
        result = None

        for _ in range(runs):
            tracemalloc.start()
            t0 = time.perf_counter()
            result = self.func(n)
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            times_raw.append(elapsed)
            mems_raw.append(peak / 1024)

        t_mean = statistics.mean(times_raw)
        t_std = statistics.stdev(times_raw) if runs > 1 else 0.0
        m_mean = statistics.mean(mems_raw)

        self.ns.append(n)
        self.times.append(t_mean)
        self.times_std.append(t_std)
        self.memories.append(m_mean)
        return t_mean, t_std, m_mean, result

    def measure_all_repeated(self, ns: list, runs: int = 10) -> list:
        """
        Llama a measure_repeated() para cada n en la lista.
        Devuelve lista de (n, t_mean, t_std, mem_mean, resultado).
        """
        results = []
        for n in ns:
            t_mean, t_std, m_mean, r = self.measure_repeated(n, runs)
            results.append((n, t_mean, t_std, m_mean, r))
            print(
                f"  n={n:>15,}  t_medio={t_mean:.6f}s ±{t_std:.6f}  "
                f"RAM={m_mean:.4f} KB  resultado={r}"
            )
        return results

    # ------------------------------------------------------------------
    # Gráficas individuales
    # ------------------------------------------------------------------

    def plot(self, title: str = ""):
        """
        Genera dos gráficas: tiempo vs n  y  RAM vs n.
        Si hay datos repetidos, muestra banda de ±1σ en el tiempo.
        """
        if not self.ns:
            print("Sin datos para graficar. Ejecuta measure() primero.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        main_title = title or self.label
        fig.suptitle(main_title, fontsize=13, fontweight="bold")

        t_arr = self.times
        std_arr = self.times_std

        # --- Tiempo ---
        ax1.plot(self.ns, t_arr, marker="o", color="steelblue", linewidth=2)
        if any(s > 0 for s in std_arr):
            lo = [t - s for t, s in zip(t_arr, std_arr)]
            hi = [t + s for t, s in zip(t_arr, std_arr)]
            ax1.fill_between(self.ns, lo, hi, alpha=0.2, color="steelblue",
                             label="±1σ")
            ax1.legend()
        ax1.set_xlabel("n")
        ax1.set_ylabel("Tiempo medio (s)")
        ax1.set_title("Tiempo de cálculo vs n")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

        # --- Memoria ---
        ax2.plot(self.ns, self.memories, marker="s", color="tomato", linewidth=2)
        ax2.set_xlabel("n")
        ax2.set_ylabel("Memoria RAM media (KB)")
        ax2.set_title("Memoria RAM vs n")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Utilidad
    # ------------------------------------------------------------------

    def reset(self):
        """Limpia los datos acumulados."""
        self.ns.clear()
        self.times.clear()
        self.times_std.clear()
        self.memories.clear()


# ----------------------------------------------------------------------
# Función de comparación entre varios Profilers
# ----------------------------------------------------------------------

COLORS = ["steelblue", "tomato", "seagreen", "darkorchid", "darkorange"]
MARKERS = ["o", "s", "^", "D", "v"]


def plot_comparison(profilers: list, title: str = "Comparación de algoritmos",
                    logy: bool = False):
    """
    Grafica el tiempo medio de ejecución de varios Profilers en un
    único plot.  Cada Profiler debe tener datos cargados (measure_all
    o measure_all_repeated).

    Parameters
    ----------
    profilers : lista de Profiler ya ejecutados.
    title     : título de la figura.
    logy      : usar escala logarítmica en el eje y (útil cuando los
                tiempos difieren en órdenes de magnitud).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i, p in enumerate(profilers):
        color = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]
        ax.plot(p.ns, p.times, marker=marker, color=color,
                linewidth=2, label=p.label)
        # banda ±1σ si hay desviación
        if any(s > 0 for s in p.times_std):
            lo = [t - s for t, s in zip(p.times, p.times_std)]
            hi = [t + s for t, s in zip(p.times, p.times_std)]
            ax.fill_between(p.ns, lo, hi, alpha=0.15, color=color)

    ax.set_xlabel("n", fontsize=11)
    ax.set_ylabel("Tiempo medio (s)", fontsize=11)
    ax.set_title("Tiempo medio de ejecución vs n")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.show()
