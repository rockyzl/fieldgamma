# R and Quarto cross-check

The Python runner writes prediction-level output. R independently recomputes
the classification/rejection metrics, performs a stratified descriptive
bootstrap, and checks a gross-count Poisson rate ratio. Quarto renders the
review without changing the immutable experiment run directory.

```bash
micromamba create -y -n fieldgamma-r -c conda-forge \
  r-base=4.4 r-jsonlite r-ggplot2 r-knitr r-rmarkdown quarto

RUN_DIR="$PWD/artifacts/runs/formal-v1-20260825"
PUBLICATION_DIR="$PWD/artifacts/publication/formal-v1-20260825"
mkdir -p "$PUBLICATION_DIR"

micromamba run -n fieldgamma-r Rscript scripts/verify_results.R \
  "$RUN_DIR" "$PUBLICATION_DIR"

FIELDGAMMA_RUN_DIR="$RUN_DIR" \
FIELDGAMMA_PUBLICATION_DIR="$PUBLICATION_DIR" \
micromamba run -n fieldgamma-r quarto render \
  notebooks/limited_data_statistics_R.qmd \
  --output-dir "$PUBLICATION_DIR"
```

The bootstrap intervals describe the frozen synthetic population only. They
must not be presented as real-detector or field-performance uncertainty.
