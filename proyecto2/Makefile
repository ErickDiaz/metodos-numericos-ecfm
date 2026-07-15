PAPER   = paper
LATEX   = pdflatex
PYTHON  = poetry run python
FIGURES = thermodynamics.png finite_size_scaling.png critical_slowdown.png \
          ml_phase_classifier.png nn_architecture.png

.PHONY: all figures pdf clean distclean

## Objetivo principal: figuras + PDF
all: figures pdf

## Genera todas las figuras necesarias
figures: $(FIGURES)

thermodynamics.png: thermodynamics.py ising.py
	$(PYTHON) thermodynamics.py

finite_size_scaling.png: finite_size_scaling.py ising.py thermodynamics.py
	$(PYTHON) finite_size_scaling.py

critical_slowdown.png: critical_slowdown.py ising.py
	$(PYTHON) critical_slowdown.py

ml_phase_classifier.png: ising_ml.py ising.py
	$(PYTHON) ising_ml.py

## Diagrama de arquitectura (PlotNeuralNet/TikZ, no depende de poetry)
nn_architecture.png: nn_diagram/architecture.tex
	cd nn_diagram && $(LATEX) -interaction=nonstopmode architecture.tex; true
	cd nn_diagram && pdftoppm -png -r 300 architecture.pdf architecture
	cp nn_diagram/architecture-1.png nn_architecture.png

## Compila el PDF (dos pasadas para referencias)
pdf: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex $(FIGURES)
	$(LATEX) -interaction=nonstopmode $(PAPER).tex; true
	$(LATEX) -interaction=nonstopmode $(PAPER).tex; true

## Limpieza de archivos auxiliares de LaTeX
clean:
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out \
	       $(PAPER).bbl $(PAPER).blg $(PAPER).toc \
	       $(PAPER).lof $(PAPER).lot $(PAPER).synctex.gz \
	       nn_diagram/architecture.aux nn_diagram/architecture.log \
	       nn_diagram/architecture-1.png

## Limpieza completa (incluyendo figuras y PDF)
distclean: clean
	rm -f $(PAPER).pdf $(FIGURES) nn_diagram/architecture.pdf
