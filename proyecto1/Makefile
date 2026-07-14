PAPER   = paper
LATEX   = pdflatex
BIBTEX  = bibtex
FIGURES = analisis_numerico.png pinn_resultado.png separacion_sombra.png phase_space_double.png
PYTHON  = poetry run python

.PHONY: all figures pdf clean distclean

## Objetivo principal: figuras + PDF
all: figures pdf

## Genera todas las figuras necesarias
figures: analisis_numerico.png pinn_resultado.png separacion_sombra.png phase_space_double.png

analisis_numerico.png: numerics.py
	$(PYTHON) numerics.py

pinn_resultado.png: pinn.py
	$(PYTHON) pinn.py

separacion_sombra.png phase_space_double.png: chaos_analysis.py
	$(PYTHON) chaos_analysis.py

## Compila el PDF (dos pasadas para referencias)
pdf: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex $(FIGURES)
	$(LATEX) -interaction=nonstopmode $(PAPER).tex; true
	$(LATEX) -interaction=nonstopmode $(PAPER).tex; true

## Limpieza de archivos auxiliares de LaTeX
clean:
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out \
	       $(PAPER).bbl $(PAPER).blg $(PAPER).toc \
	       $(PAPER).lof $(PAPER).lot $(PAPER).synctex.gz

## Limpieza completa (incluyendo figuras y PDF)
distclean: clean
	rm -f $(PAPER).pdf $(FIGURES)
