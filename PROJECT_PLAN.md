# FieldGamma implementation plan

## Objective

Build a reproducible engineering study of limited-data radioisotope
identification under count scarcity and synthetic domain shift, then connect
the selected model to an ANSI N42 spectrum-ingestion and sensor-replay service.

The project is an **independent prototype**. It is not a field deployment, an
instrument certification, a nuclear-safety system, or evidence of institutional
endorsement.

## Frozen scientific question

> Under a fixed synthetic gamma-spectra protocol, how do a Poisson template
> baseline and common machine-learning classifiers change as the labeled
> training budget moves from 1 to 5, 10, and 25 spectra per isotope, and how
> much performance is lost under lower-count, shifted-background, calibration-
> drift, and resolution-degradation tests?

Primary metric: macro-F1 on the frozen shifted-condition test set.

Secondary metrics: probability of detection, false-alarm rate, multiclass
Brier score, expected calibration error, inference latency, time-to-detect in
replay, and the in-distribution versus shifted-background performance gap.

## Evidence boundaries

- Synthetic spectra are generated from public GADRAS-derived Falcon 5000 seed
  signatures distributed with Sandia's BALDR study and processed with PyRIID.
- Public N42 files are used to test format ingestion and replay, not to claim
  independently measured classifier performance.
- The protected test labels are opened once by the experiment runner after the
  model choices and thresholds are fixed from training/validation data.
- No result is publication-ready until the run manifest, metrics, provenance,
  Python/R cross-check, and failure tests all pass.

## Delivery phases

1. **Provenance and ingestion**
   - Pin upstream repositories and data hashes.
   - Parse N42 live time, energy calibration, channel counts, and metadata.
   - Cross-check the parser against SandiaSpecUtils.
2. **Limited-data benchmark**
   - Freeze isotope classes, splits, seeds, sample budgets, and shift recipes.
   - Compare Poisson template, logistic regression, random forest, XGBoost,
     and a small 1D CNN when the smoke-test runtime stays within budget.
   - Calibrate an unknown/abstain threshold on validation data only.
3. **Statistical review in R**
   - Recompute summary metrics from prediction-level output.
   - Add bootstrap confidence intervals and a Poisson rate-ratio check.
   - Fail if Python and R disagree outside the frozen tolerance.
4. **Sensor replay and service**
   - Provide file replay and simulated live-stream adapters.
   - Serve health, prediction, replay, and metrics endpoints with structured
     logs, validation, drift flags, and deterministic failure tests.
5. **Public release**
   - Publish the code and immutable run artifacts.
   - Add a bilingual SciencesLoop demo and case study.
   - State the synthetic-data and no-field-deployment limitations beside every
     public performance result.

## Hard gates

- No train/test overlap by row ID or RNG lineage.
- No hyperparameter, model, or threshold choice from protected test labels.
- No metric in README/site copy unless it exists in the immutable run summary.
- No claim of measured detector performance from a synthetic benchmark.
- No claim of field or hardware integration from a replay/emulator.

