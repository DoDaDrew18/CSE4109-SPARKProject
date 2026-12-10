# Final report

`SPARK_Final_Report.pdf` is the compiled report. Everything needed to rebuild it is here.

## Build

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or upload this folder to Overleaf and compile `main.tex`.

## Files

| file | what it is |
|---|---|
| `main.tex` | report source (NeurIPS 2025 style, `preprint` option, footer set to the CSE 4109 course line) |
| `refs.bib` | bibliography |
| `neurips_2025.sty` | official NeurIPS 2025 style file |
| `figs/fig_timeline_chi.png` | Figure 2, copied from `demo/fig_timeline_chi.png` |
| `figs/us_map.png` | Figure 3, the national map from the final demo deck |
| `SPARK_Final_Report.pdf` | compiled report |

Figure 1 (pipeline) is drawn in TikZ inside `main.tex`.

## Where the numbers come from

Every result in the report is taken from the repository README (verified numbers)
and the three demo decks (Demo I, Demo II, final demo). The news-labeling agreement
numbers (human-human kappa 0.73, LLM-human kappa 0.74) come from the final demo deck.

## Before submitting

- Remove the two red bracketed notes (AI Usage, Peer Review).
- Each member submits their own Peer Review section; the rest of the report is identical.
