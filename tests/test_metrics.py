import numpy as np

from fieldgamma.data import BACKGROUND_LABEL, SpectrumDataset
from fieldgamma.metrics import UNKNOWN_LABEL, choose_threshold, evaluate_known


class PeakModel:
    classes_ = np.asarray(["A", "B"])

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        total = counts.sum(axis=1, keepdims=True)
        return counts[:, :2] / total


def dataset(counts: list[list[float]], labels: list[str], prefix: str) -> SpectrumDataset:
    array = np.asarray(counts, dtype=float)
    return SpectrumDataset(
        counts=array,
        labels=np.asarray(labels),
        row_ids=np.asarray([f"{prefix}:{i}" for i in range(len(labels))]),
        live_time_seconds=np.ones(len(labels)),
        snr=np.ones(len(labels)),
        condition=np.asarray([prefix] * len(labels)),
    )


def test_threshold_respects_background_false_alarm_target() -> None:
    model = PeakModel()
    known = dataset([[9, 1], [1, 9]], ["A", "B"], "known")
    background = dataset([[5, 5], [5.5, 4.5]], [BACKGROUND_LABEL] * 2, "background")
    choice = choose_threshold(model, known, background, [0.5, 0.7, 0.9], 0.05)
    assert choice.threshold == 0.9
    metrics, predictions, _ = evaluate_known(model, known, choice.threshold)
    assert metrics["macro_f1"] == 1.0
    assert UNKNOWN_LABEL not in predictions
