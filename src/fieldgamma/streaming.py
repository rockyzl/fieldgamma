from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from fieldgamma.io.n42 import N42Measurement, parse_n42
from fieldgamma.metrics import UNKNOWN_LABEL, threshold_predictions


def rebin_counts(counts: np.ndarray, target_channels: int) -> np.ndarray:
    source = np.asarray(counts, dtype=np.float64)
    if source.ndim != 1 or not np.all(np.isfinite(source)) or np.any(source < 0):
        raise ValueError("Spectrum must be a finite, non-negative 1-D array")
    if target_channels <= 0 or source.size < target_channels:
        raise ValueError("target_channels must be positive and no larger than the source")
    if source.size == target_channels:
        return source.copy()
    edges = np.linspace(0, source.size, target_channels + 1)
    cumulative = np.concatenate([[0.0], np.cumsum(source)])
    rebinned_cumulative = np.interp(edges, np.arange(source.size + 1), cumulative)
    rebinned = np.diff(rebinned_cumulative)
    if not np.isclose(rebinned.sum(), source.sum(), rtol=0, atol=1e-6):
        raise ValueError("Rebinning did not preserve total counts")
    return rebinned


@dataclass(frozen=True)
class ReplayFrame:
    sequence: int
    elapsed_seconds: float
    counts: np.ndarray
    cumulative_counts: np.ndarray


class FileReplayAdapter:
    def __init__(self, measurement: N42Measurement, target_channels: int = 512):
        self.measurement = measurement
        self.target_channels = target_channels
        self._counts = rebin_counts(measurement.counts, target_channels)

    @classmethod
    def from_n42(cls, path: str | Path, target_channels: int = 512) -> FileReplayAdapter:
        document = parse_n42(path)
        return cls(document.measurements[0], target_channels=target_channels)

    def replay(self, frame_seconds: float = 1.0, seed: int = 73) -> Iterator[ReplayFrame]:
        if frame_seconds <= 0:
            raise ValueError("frame_seconds must be positive")
        frames = max(1, int(np.ceil(self.measurement.live_time_seconds / frame_seconds)))
        probabilities = self._counts / max(float(self._counts.sum()), 1.0)
        rate = float(self._counts.sum()) / self.measurement.live_time_seconds
        rng = np.random.default_rng(seed)
        cumulative = np.zeros_like(self._counts)
        for sequence in range(1, frames + 1):
            frame_total = int(rng.poisson(rate * frame_seconds))
            frame = rng.multinomial(frame_total, probabilities).astype(np.float64)
            cumulative += frame
            yield ReplayFrame(
                sequence=sequence,
                elapsed_seconds=min(sequence * frame_seconds, self.measurement.live_time_seconds),
                counts=frame,
                cumulative_counts=cumulative.copy(),
            )


@dataclass
class InferenceEngine:
    model: object
    threshold: float
    channels: int

    @property
    def classes(self) -> np.ndarray:
        return np.asarray(self.model.classes_)

    @classmethod
    def from_run(cls, run_dir: str | Path) -> InferenceEngine:
        root = Path(run_dir)
        metadata = json.loads((root / "model" / "metadata.json").read_text(encoding="utf-8"))
        if metadata["format"] != "joblib":
            raise ValueError("The FastAPI loader currently accepts the selected joblib model only")
        model = joblib.load(root / "model" / "selected.joblib")
        return cls(
            model=model,
            threshold=float(metadata["threshold"]),
            channels=int(metadata["channels"]),
        )

    def predict(self, counts: np.ndarray, *, include_latency: bool = True) -> dict[str, object]:
        started = time.perf_counter()
        spectrum = np.asarray(counts, dtype=np.float64)
        if spectrum.shape != (self.channels,):
            raise ValueError(f"Expected {self.channels} channels, received {spectrum.shape}")
        if not np.all(np.isfinite(spectrum)) or np.any(spectrum < 0):
            raise ValueError("Counts must be finite and non-negative")
        if spectrum.sum() <= 0:
            raise ValueError("Spectrum must contain at least one count")
        probabilities = self.model.predict_proba(spectrum[np.newaxis, :])
        predicted = threshold_predictions(probabilities, self.classes, self.threshold)[0]
        ranked = sorted(
            (
                {"isotope": str(label), "probability": float(probability)}
                for label, probability in zip(self.classes, probabilities[0])
            ),
            key=lambda row: row["probability"],
            reverse=True,
        )
        confidence = float(probabilities[0].max())
        result: dict[str, object] = {
            "isotope": predicted,
            "confidence": confidence,
            "alarm": predicted != UNKNOWN_LABEL,
            "uncertain": predicted == UNKNOWN_LABEL,
            "threshold": self.threshold,
            "total_counts": float(spectrum.sum()),
            "ranked_probabilities": ranked,
            "prototype_boundary": "synthetic-benchmark model; not a field or safety decision",
        }
        if include_latency:
            result["latency_ms"] = (time.perf_counter() - started) * 1000.0
        return result
