from pathlib import Path

import numpy as np

from fieldgamma.streaming import InferenceEngine

ROOT = Path(__file__).resolve().parents[1]


def test_released_model_loads_and_returns_bounded_decision() -> None:
    engine = InferenceEngine.from_run(ROOT / "artifacts" / "models" / "fieldgamma-v1")
    result = engine.predict(np.ones(engine.channels, dtype=np.float64))
    assert engine.channels == 512
    assert result["prototype_boundary"] == (
        "synthetic-benchmark model; not a field or safety decision"
    )
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["ranked_probabilities"]) == 6
