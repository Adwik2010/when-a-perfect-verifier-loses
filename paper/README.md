# Build the paper

Open `main.tex` in a LaTeX editor, or run this sequence in the directory containing it using TeX Live with pdfLaTeX and BibTeX.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The result is `main.pdf`. Figures are drawn with TikZ. A standard TeX Live installation supplies the LaTeX packages, including natbib and fancyhdr. The conference style and BibTeX style are unchanged copies from the [ICLR 2027 distribution](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip). Their notices remain in the files.

The draft keeps anonymous line numbering and labels the running header as a UniWorld research draft. It does not assert review status. The AI use statement in `backmatter.tex` describes the work on this version. Follow the [workshop call](https://uniworld-ai.github.io/) and [ICLR AI disclosure policy](https://iclr.cc/Conferences/2027/AIPolicyForAuthors) when preparing a human-authored revision.
