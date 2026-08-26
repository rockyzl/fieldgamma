# Test and evaluation plan

## Decision question

Does a model trained with 1, 5, 10, or 25 synthetic labeled spectra per
isotope retain useful classification and calibrated abstention under lower
counts, shifted background, 1.2% channel calibration drift, and resolution
blur?

## Fixed evaluation lanes

1. In-distribution synthetic test: source and background conditions match the
   training envelope but use independent RNG lineages.
2. Shifted synthetic test: lower live time and SNR, higher background count
   rate, channel shift, and Gaussian resolution blur.
3. Background-only false-alarm test: independent background mixtures.
4. OOD rejection test: Cs-134, Cs-137, and Mo-99 seeds excluded from training.
5. N42 compatibility test: parse and replay a public SpecUtils fixture and
   cross-check channel counts, total counts, live time, and energy calibration.

## Metrics

- Macro-F1 across the six known isotope classes.
- Probability of detection after the validation-selected abstention threshold.
- Background false-alarm rate.
- OOD unknown-rejection rate.
- Multiclass Brier score and expected calibration error.
- Per-spectrum inference latency and median replay time-to-detect.

## Selection and test boundary

Model settings are fixed before the run. CNN epoch count is selected by early
stopping on validation loss. The abstention threshold is chosen from the fixed
grid using validation known spectra and validation background only. Test labels
are used for reporting, never for threshold or model changes.

## Failure tests

- malformed or prefix-broken N42 XML;
- invalid counted-zero runs;
- negative, nonfinite, empty, and wrong-channel spectra;
- truncated payloads and oversized N42 requests;
- background false alarms and OOD confident misclassification;
- calibration drift and resolution degradation;
- replay determinism, frame ordering, and cumulative-count monotonicity;
- run timeout, RSS ceiling, incomplete terminal state, and artifact hash drift.

## Claim boundary

Passing this plan supports a claim about a synthetic benchmark and software
integration prototype. It does not establish measured detector performance,
hardware integration, field deployment, or fitness for operational use.

