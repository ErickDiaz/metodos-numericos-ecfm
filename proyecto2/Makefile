PAPER   = paper
LATEX   = pdflatex
PYTHON  = poetry run python
FIGURES = observables.png finite_size_scaling.png algorithm_comparison.png

.PHONY: all figures pdf clean distclean

## Objetivo principal: figuras + PDF
all: figures pdf

## Genera todas las figuras necesarias
figures: $(FIGURES)

observables.png: observables.py percolation.py
	$(PYTHON) observables.py

finite_size_scaling.png: finite_size_scaling.py percolation.py observables.py
	$(PYTHON) finite_size_scaling.py

algorithm_comparison.png: algorithm_comparison.py percolation.py observables.py
	$(PYTHON) algorithm_comparison.py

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
