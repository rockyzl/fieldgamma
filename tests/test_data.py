from pathlib import Path

import pytest

from fieldgamma.config import load_protocol
from fieldgamma.data import build_dataset_bundle, limited_training_subset


def test_bundle_is_disjoint_and_balanced() -> None:
    if not Path("data/raw/U-235_th_FALCON_11MIN_fg_seeds.h5").exists():
        pytest.skip("run scripts/fetch_data.py to enable data integration test")
    protocol = load_protocol("configs/protocol.yaml")
    bundle = build_dataset_bundle("data/raw", protocol.data, seed=17)
    bundle.assert_disjoint()
    subset = limited_training_subset(bundle.train_pool, bundle.isotope_classes, 5, 17)
    assert subset.counts.shape == (30, 512)
    assert {label: (subset.labels == label).sum() for label in bundle.isotope_classes} == {
        label: 5 for label in bundle.isotope_classes
    }
