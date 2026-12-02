# Manuscript

Build from this folder (figures are read from `../figures/`, written by `python analyze.py report`):

```bash
cd paper && latexmk -pdf main.tex
```

Target: *Algorithms* (MDPI). Move into the MDPI LaTeX template before submitting.

## MDPI submission version

`mdpi/main.tex` is the same paper in MDPI's class (journal `algorithms`), with the abstract cut to MDPI's 200-word limit and MDPI's back-matter fields. To build it on Overleaf:

1. New Project → Templates → **MDPI Article Template**.
2. Delete `template.tex`; upload `mdpi/main.tex` and `refs.bib`.
3. Create a folder `figures/` and upload the four PNGs from `../figures/`.
4. Menu → Main document: `main.tex`. Recompile.
