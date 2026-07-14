# Proyecto 1 — Péndulo Simple y Doble

Análisis numérico del péndulo simple y doble: comparación de cuatro integradores
(Euler explícito, Euler simpléctico, RK4, Velocity Verlet), conservación de
energía, análisis de caos determinista (péndulo sombra y exponente de
Lyapunov), y una Red Neuronal Informada por la Física (PINN) para el péndulo
simple.

## Estructura

- `numerics.py` — integradores y análisis de convergencia para el péndulo simple
- `pendulum.py` — simulación interactiva (pygame) del péndulo simple y doble
- `chaos_analysis.py` — separación del péndulo sombra y estimación del exponente de Lyapunov
- `pinn.py` — PINN con backpropagación analítica (numpy/scipy)
- `proyecto1.ipynb` — notebook integrador
- `paper.tex` — paper en LaTeX
- `Makefile` — regenera figuras y compila el PDF del paper

## Uso

```bash
poetry install
poetry run jupyter notebook proyecto1.ipynb
```

Simulación interactiva:

```bash
poetry run python pendulum.py
```

`TAB` alterna péndulo simple/doble, `R` reinicia, `Q`/`ESC` cierra.

Reproducir figuras y el PDF del paper:

```bash
make all
```

## Resultados principales

- Los integradores simplécticos (Euler simpléctico, Velocity Verlet) mantienen
  la energía acotada sin deriva secular; RK4 tiene la menor deriva absoluta
  pero no es simpléctico.
- El péndulo doble exhibe caos determinista para energías iniciales
  suficientemente altas, con exponentes de Lyapunov entre 0.3 y 1.7 s⁻¹ según
  el preset, sin una tendencia monótona con la energía inicial.
- Una PINN entrenada con 20 puntos ruidosos reproduce la solución del péndulo
  simple con precisión comparable al ruido de los datos.

Detalle completo en `paper.tex` (compilar con `make pdf`).
