.PHONY: all report slides beamer clean
all: report
report:
	latexmk -lualatex -interaction=nonstopmode -halt-on-error deliverable_4.2.tex
slides:
	latexmk -lualatex -interaction=nonstopmode -halt-on-error d_4.2_slides.tex
beamer: slides
clean:
	latexmk -c deliverable_4.2.tex d_4.2_slides.tex
