import numpy as np
from fastapi.testclient import TestClient

from fieldgamma.api import create_app
from fieldgamma.streaming import InferenceEngine, rebin_counts


class PeakModel:
    classes_ = np.asarray(["A", "B"])

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        normalized = counts[:, :2] / counts[:, :2].sum(axis=1, keepdims=True)
        return normalized


def test_rebin_preserves_counts() -> None:
    source = np.arange(1, 17, dtype=float)
    rebinned = rebin_counts(source, 4)
    assert rebinned.shape == (4,)
    assert rebinned.sum() == source.sum()


def test_predict_and_failure_metrics() -> None:
    client = TestClient(create_app(InferenceEngine(PeakModel(), threshold=0.7, channels=2)))
    response = client.post("/v1/predict", json={"counts": [9, 1]})
    assert response.status_code == 200
    assert response.json()["isotope"] == "A"
    invalid = client.post("/v1/predict", json={"counts": [1, -1]})
    assert invalid.status_code == 422
    metrics = client.get("/metrics").json()
    assert metrics["requests"] == 2
    assert metrics["errors"] == 1


def test_replay_is_deterministic() -> None:
    client = TestClient(create_app(InferenceEngine(PeakModel(), threshold=0.7, channels=2)))
    payload = {"counts": [90, 10], "live_time_seconds": 3, "frame_seconds": 1, "seed": 7}
    first = client.post("/v1/replay", json=payload)
    second = client.post("/v1/replay", json=payload)
    assert first.status_code == 200
    assert first.json() == second.json()
    cumulative_totals = [event["decision"]["total_counts"] for event in first.json()["events"]]
    assert cumulative_totals == sorted(cumulative_totals)
