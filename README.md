# FieldGamma

FieldGamma is an independent, source-grounded prototype for testing
radioisotope classifiers when labeled gamma spectra are scarce. It connects a
limited-data benchmark to ANSI N42 ingestion, sensor replay, FastAPI inference,
structured monitoring, and failure tests.

The first public release is intentionally bounded:

- training and benchmark spectra are **synthetic**, generated with PyRIID from
  public GADRAS-derived seed signatures distributed with Sandia's BALDR study;
- N42 files demonstrate format interoperability and replay, not independent
  measured classifier performance;
- the service is a streaming sensor-integration **prototype**, not a hardware
  or field deployment and not a safety or security decision system.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the frozen question and gates and
[data/DATA_PROVENANCE.md](data/DATA_PROVENANCE.md) for exact source boundaries.

## Intended workflow

```text
public gamma seed signatures + N42 fixtures
  -> provenance and format validation
  -> controlled limited-data synthesis
  -> Poisson / logistic / RF / XGBoost / 1D-CNN comparison
  -> shifted-condition and abstention evaluation
  -> R bootstrap and rate-model cross-check
  -> FastAPI sensor replay, monitoring, and failure tests
```

Measured results will be inserted only after the governed run completes. Until
then, this README is a protocol and engineering description, not a performance
claim.

## Development

```bash
uv sync --extra dev
uv run python scripts/fetch_data.py
uv run pytest
uv run fieldgamma smoke
uv run fieldgamma run --config configs/protocol.yaml
```

The R/Quarto report is executed in an isolated micromamba environment; exact
commands are documented in `notebooks/README.md`.

## License

FieldGamma code is MIT licensed. Upstream data and tool licenses remain with
their respective projects and are documented in the provenance file.

