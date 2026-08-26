from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from sklearn.metrics import f1_score

from fieldgamma.data import BACKGROUND_LABEL, SpectrumDataset
from fieldgamma.models import ProbabilisticClassifier

UNKNOWN_LABEL = "__unknown__"


def multiclass_brier(labels: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float:
    lookup = {label: index for index, label in enumerate(classes.tolist())}
    truth = np.zeros_like(probabilities, dtype=np.float64)
    for row, label in enumerate(labels):
        if label in lookup:
            truth[row, lookup[label]] = 1.0
    return float(np.mean(np.sum((probabilities - truth) ** 2, axis=1)))


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, bins: int = 10
) -> float:
    confidence = probabilities.max(axis=1)
    prediction = classes[probabilities.argmax(axis=1)]
    correct = prediction == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def threshold_predictions(
    probabilities: np.ndarray, classes: np.ndarray, threshold: float
) -> np.ndarray:
    confidence = probabilities.max(axis=1)
    prediction = classes[probabilities.argmax(axis=1)].astype(object)
    prediction[confidence < threshold] = UNKNOWN_LABEL
    return prediction.astype(str)


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    validation_macro_f1: float
    validation_detection_probability: float
    validation_false_alarm_rate: float


def choose_threshold(
    model: ProbabilisticClassifier,
    validation_known: SpectrumDataset,
    validation_background: SpectrumDataset,
    grid: list[float],
    target_false_alarm_rate: float,
) -> ThresholdChoice:
    known_probabilities = model.predict_proba(validation_known.counts)
    background_probabilities = model.predict_proba(validation_background.counts)
    candidates: list[ThresholdChoice] = []
    for threshold in grid:
        predictions = threshold_predictions(known_probabilities, model.classes_, threshold)
        macro_f1 = f1_score(
            validation_known.labels,
            predictions,
            labels=model.classes_.tolist(),
            average="macro",
            zero_division=0,
        )
        candidates.append(
            ThresholdChoice(
                threshold=float(threshold),
                validation_macro_f1=float(macro_f1),
                validation_detection_probability=float(np.mean(predictions != UNKNOWN_LABEL)),
                validation_false_alarm_rate=float(
                    np.mean(background_probabilities.max(axis=1) >= threshold)
                ),
            )
        )
    feasible = [
        candidate
        for candidate in candidates
        if candidate.validation_false_alarm_rate <= target_false_alarm_rate
    ]
    pool = feasible or candidates
    return max(
        pool,
        key=lambda candidate: (
            candidate.validation_macro_f1,
            candidate.validation_detection_probability,
            -candidate.validation_false_alarm_rate,
            candidate.threshold,
        ),
    )


def timed_predict_proba(
    model: ProbabilisticClassifier, counts: np.ndarray, repeats: int = 3
) -> tuple[np.ndarray, float]:
    model.predict_proba(counts[: min(8, len(counts))])
    durations = []
    probabilities = None
    for _ in range(repeats):
        started = time.perf_counter()
        probabilities = model.predict_proba(counts)
        durations.append(time.perf_counter() - started)
    assert probabilities is not None
    latency_ms = min(durations) * 1000.0 / max(1, len(counts))
    return probabilities, float(latency_ms)


def evaluate_known(
    model: ProbabilisticClassifier, dataset: SpectrumDataset, threshold: float
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    probabilities, latency_ms = timed_predict_proba(model, dataset.counts)
    predictions = threshold_predictions(probabilities, model.classes_, threshold)
    metrics = {
        "macro_f1": float(
            f1_score(
                dataset.labels,
                predictions,
                labels=model.classes_.tolist(),
                average="macro",
                zero_division=0,
            )
        ),
        "probability_of_detection": float(np.mean(predictions != UNKNOWN_LABEL)),
        "multiclass_brier": multiclass_brier(dataset.labels, probabilities, model.classes_),
        "expected_calibration_error": expected_calibration_error(
            dataset.labels, probabilities, model.classes_
        ),
        "inference_latency_ms_per_spectrum": latency_ms,
    }
    return metrics, predictions, probabilities


def evaluate_negative(
    model: ProbabilisticClassifier, dataset: SpectrumDataset, threshold: float
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    probabilities, latency_ms = timed_predict_proba(model, dataset.counts)
    predictions = threshold_predictions(probabilities, model.classes_, threshold)
    alarm_rate = float(np.mean(predictions != UNKNOWN_LABEL))
    metric_name = "false_alarm_rate" if dataset.labels[0] == BACKGROUND_LABEL else "ood_miss_rate"
    metrics = {
        metric_name: alarm_rate,
        "unknown_rejection_rate": 1.0 - alarm_rate,
        "inference_latency_ms_per_spectrum": latency_ms,
    }
    return metrics, predictions, probabilities


def replay_time_to_detect(
    model: ProbabilisticClassifier,
    dataset: SpectrumDataset,
    threshold: float,
    *,
    max_seconds: int = 12,
    seed: int = 991,
) -> float:
    rng = np.random.default_rng(seed)
    sample_count = min(120, len(dataset.counts))
    spectra = np.asarray(dataset.counts[:sample_count], dtype=np.float64)
    live_times = np.asarray(dataset.live_time_seconds[:sample_count], dtype=np.float64)
    totals = spectra.sum(axis=1)
    distributions = spectra / np.maximum(totals[:, np.newaxis], 1.0)
    expected_rates = totals / np.maximum(live_times, 1e-6)
    cumulative = np.zeros_like(spectra)
    detection_times = np.full(sample_count, np.nan, dtype=np.float64)
    active = np.ones(sample_count, dtype=bool)

    # Batch inference by replay second. This preserves deterministic seeded
    # replay while avoiding thousands of single-row model calls.
    for second in range(1, max_seconds + 1):
        active_indices = np.flatnonzero(active)
        if not len(active_indices):
            break
        for index in active_indices:
            frame_total = int(rng.poisson(expected_rates[index]))
            cumulative[index] += rng.multinomial(frame_total, distributions[index])
        probabilities = model.predict_proba(cumulative[active_indices])
        predictions = threshold_predictions(probabilities, model.classes_, threshold)
        detected_indices = active_indices[predictions != UNKNOWN_LABEL]
        detection_times[detected_indices] = float(second)
        active[detected_indices] = False

    finite = detection_times[np.isfinite(detection_times)]
    return float(np.median(finite)) if len(finite) else float("nan")


def prediction_rows(
    *,
    dataset: SpectrumDataset,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    model: str,
    budget: int,
    seed: int,
    split: str,
    threshold: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(len(dataset.labels)):
        row: dict[str, object] = {
            "row_id": dataset.row_ids[index],
            "split": split,
            "seed": seed,
            "budget_per_class": budget,
            "model": model,
            "true_label": dataset.labels[index],
            "predicted_label": predictions[index],
            "confidence": float(probabilities[index].max()),
            "threshold": threshold,
            "total_counts": float(dataset.counts[index].sum()),
            "live_time_seconds": float(dataset.live_time_seconds[index]),
            "snr": float(dataset.snr[index]),
        }
        for class_index, label in enumerate(classes):
            row[f"p_{label}"] = float(probabilities[index, class_index])
        rows.append(row)
    return rows
