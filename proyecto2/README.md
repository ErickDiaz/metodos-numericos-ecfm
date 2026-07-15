# Proyecto 2 — Modelo de Ising 2D: Monte Carlo y Clasificación de Fase con ML

Modelo de Ising 2D simulado con Metropolis y el algoritmo de cluster de
Wolff: termodinámica de equilibrio, escalamiento de tamaño finito,
comparación de *critical slowing down* entre ambos algoritmos, y
clasificación de la fase (ordenada/desordenada) mediante una red neuronal
entrenada sobre configuraciones de espín crudas, sin conocer $T_c$ de
antemano (esquema de confusión de Van Nieuwenburg et al., 2017).

## Estructura

- `ising.py` — núcleo: lattice, energía, Metropolis (vectorizado tipo
  tablero de ajedrez), Wolff, $T_c$ exacta de Onsager
- `thermodynamics.py` — energía, magnetización, calor específico,
  susceptibilidad vs. T, con errores de bloques/jackknife
- `finite_size_scaling.py` — extracción de exponentes críticos
  ($\gamma/\nu$, $\beta/\nu$, $1/\nu$) y colapso de datos
- `critical_slowdown.py` — tiempo de autocorrelación integrado,
  Metropolis vs. Wolff, exponente dinámico $z$
- `ising_ml.py` — MLP (backprop manual + `scipy.optimize` L-BFGS-B, mismo
  estilo que `pinn.py` de proyecto1) que clasifica fase ordenada/desordenada
  a partir de configuraciones de Monte Carlo, y esquema de confusión para
  estimar $T_c$ sin usarla como entrada
- `nn_diagram/` — diagrama de arquitectura de la red generado con las
  macros de TikZ de [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet)
  (vendorizadas aquí, MIT License — ver `nn_diagram/LICENSE-PlotNeuralNet.txt`)
- `proyecto2.ipynb` — notebook integrador
- `paper.tex` — paper en LaTeX
- `Makefile` — regenera figuras y compila el PDF del paper
- `_percolacion_exploracion/` — exploración archivada de percolación de
  sitios 2D (tema descartado para este proyecto; se conserva el código por
  si se retoma en el futuro)

## Uso

```bash
poetry install
poetry run jupyter notebook proyecto2.ipynb
```

Reproducir figuras y el PDF del paper:

```bash
make all
```

## Resultados principales

- La termodinámica (energía, magnetización, calor específico,
  susceptibilidad) reproduce cualitativamente la transición de segundo
  orden en $T_c \approx 2.269$ (Onsager, 1944), con el pico de
  susceptibilidad agudizándose y desplazándose hacia $T_c$ conforme crece $L$.
- Los exponentes críticos ($\gamma/\nu$, $\beta/\nu$, $1/\nu$) se recuperan
  vía escalamiento de tamaño finito, consistentes con los valores exactos
  de Onsager ($\beta=1/8$, $\gamma=7/4$, $\nu=1$).
- Wolff elimina el *critical slowing down* que sí sufre Metropolis en
  $T_c$: $\tau_{\rm Metropolis} \sim L^{z}$ con $z\approx 2$, mientras
  $\tau_{\rm Wolff}$ permanece esencialmente plano en $L$.
- Un MLP de una capa oculta entrenado sobre configuraciones de espín
  (ocultando una ventana alrededor de $T_c$ durante el entrenamiento)
  recupera $T_c$ con un error de pocos puntos porcentuales respecto al
  valor exacto de Onsager, replicando a escala reducida el resultado de
  Carrasquilla & Melko (2017).
- El esquema de confusión (Van Nieuwenburg et al., 2017), promediado sobre
  varias realizaciones para suprimir ruido estadístico, ubica $T_c$ sin
  haberla usado nunca como entrada del algoritmo.

Detalle completo en `paper.tex` (compilar con `make pdf`).
