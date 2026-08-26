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

## Governed benchmark result

The frozen v1 run completed 60 model fits across three seeds, four labeled-data
budgets, and five model families in 76.1 seconds with 1.20 GiB peak RSS. R then
recomputed four metrics for every candidate from 96,000 prediction rows; the
largest Python/R absolute difference was `1.11e-16`.

At the maximum budget of 25 synthetic spectra per isotope:

| Model | Validation macro-F1 | Shifted macro-F1 | Background false-alarm rate | OOD unknown rejection |
| --- | ---: | ---: | ---: | ---: |
| Random forest (validation-selected) | 0.961 | 0.015 | 0.067 | 0.919 |
| XGBoost | 0.961 | 0.096 | 0.263 | 0.281 |
| Poisson template | 0.956 | 0.118 | 0.870 | 0.131 |
| Logistic regression | 0.063 | 0.000 | 0.000 | 1.000 |
| 1D CNN | 0.000 | 0.000 | 0.000 | 1.000 |

The negative result is the useful result. Validation-only selection chose a
random forest with strong in-envelope classification and OOD rejection, but it
abstained on most compound-shift spectra. The Poisson template retained more
shifted detections at the cost of an operationally unacceptable background
false-alarm rate. More labeled examples alone did not solve the synthetic
simulation-shift problem.

The 1D CNN and logistic regression are retained as frozen negative controls.
They were not tuned after protected-test evaluation. This prevents the public
demo from quietly turning test feedback into a new model-selection loop.

See [`reports/results/formal-v1-20260825/`](reports/results/formal-v1-20260825/)
for the lightweight immutable result package and
[`notebooks/limited_data_statistics_R.qmd`](notebooks/limited_data_statistics_R.qmd)
for the independent statistical review.

## Development

```bash
uv sync --extra dev
uv run python scripts/fetch_data.py
uv run pytest
uv run fieldgamma smoke
uv run fieldgamma run --config configs/protocol.yaml --run-id YOUR_UNIQUE_RUN_ID
```

The R/Quarto report is executed in an isolated micromamba environment; exact
commands are documented in [`notebooks/README.md`](notebooks/README.md).

## Run the selected replay model

The committed model artifact exists to make the software-integration lane
reproducible. It is not a detector-validation claim.

```bash
export FIELDGAMMA_RUN_DIR="$PWD/artifacts/models/fieldgamma-v1"
uv run uvicorn fieldgamma.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

The API exposes `/health`, `/metrics`, `/v1/predict`, `/v1/n42/inspect`, and
`/v1/replay`. It rejects malformed, nonfinite, negative, empty, and
wrong-channel inputs and records request/error/latency telemetry.

## N42 interoperability result

The tolerant N42 parser matched SandiaSpecUtils on the public
`Mn56_DetX_Shielded.n42` fixture: 16,384 channels, 698,514 total counts, and
1,800 seconds live time matched exactly; calibrated energy edges agreed within
0.0003 keV. This proves parser compatibility on one public fixture, not
classifier validity on measured data.

## Attribution and independence

FieldGamma is an independent project by Lu Zhang. Sandia National
Laboratories, the U.S. Department of Energy, NIST, and the upstream authors do
not sponsor or endorse this project. Upstream data and tool licenses remain
with their respective projects.

## License

FieldGamma code is MIT licensed. Upstream data and tool licenses remain with
their respective projects and are documented in the provenance file.
