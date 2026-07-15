# Proyecto 2 — Percolación de Sitios en Redes 2D

Percolación de sitios en una red cuadrada 2D: algoritmo incremental de
Newman-Ziff (Union-Find), comparado contra un enfoque ingenuo de flood-fill,
escalamiento de tamaño finito y exponentes críticos, y discusión de la
conexión conceptual con la permeabilidad de fracturas y vesículas en sistemas
volcánicos.

## Estructura

- `percolation.py` — núcleo: Union-Find, algoritmo incremental de Newman-Ziff, flood-fill ingenuo
- `observables.py` — Π(p), P∞(p), S(p) para varios tamaños de red L
- `finite_size_scaling.py` — extracción de exponentes críticos y colapso de datos
- `algorithm_comparison.py` — comparación de tiempo de cómputo entre Newman-Ziff y el enfoque ingenuo
- `proyecto2.ipynb` — notebook integrador
- `paper.tex` — paper en LaTeX
- `Makefile` — regenera figuras y compila el PDF del paper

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

- El umbral de percolación numérico ($p_c \approx 0.5927$) se recupera
  correctamente; el algoritmo de Newman-Ziff se validó 100/100 contra
  flood-fill aplicado al mismo conjunto exacto de sitios ocupados.
- Newman-Ziff es ~5× más rápido que el enfoque ingenuo para obtener una curva
  de 80 valores de $p$, y la ventaja crece sin cota con la resolución deseada.
- Los exponentes críticos ($\gamma/\nu$, $\beta/\nu$, $1/\nu$) se recuperan
  con errores relativos de ~20-40% usando 5 tamaños de red y 200 muestras por
  tamaño.
- Se discute la percolación como modelo de juguete conceptual de la
  permeabilidad de redes de fracturas volcánicas — un vínculo cualitativo
  respaldado por literatura de vulcanología física, aclarando que no existe
  literatura que conecte percolación directamente con muografía.

Detalle completo en `paper.tex` (compilar con `make pdf`).
