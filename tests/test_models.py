"""Model training smoke tests against the majority-class baseline."""

from __future__ import annotations

import numpy as np

from georasterclassify.classes import CLASS_IDS
from georasterclassify.config import PipelineConfig
from georasterclassify.models.cnn import predict_tiles
from georasterclassify.models.rf import flatten_pixels
from georasterclassify.train import load_split


def _majority_baseline(labels: np.ndarray) -> float:
    """Accuracy from always predicting the most common valid class."""

    valid = labels[labels > 0]
    counts = np.bincount(valid, minlength=6)[1:]
    return float(counts.max() / counts.sum())


def test_random_forest_beats_majority_baseline(
    tiny_config: PipelineConfig, trained: dict
) -> None:
    """The RF learns useful structure rather than predicting one class."""

    val = load_split(tiny_config.cache_dir, "val")
    baseline = _majority_baseline(val["labels"])
    assert trained["rf"].val_accuracy > baseline
    pixels, labels = flatten_pixels(val)
    valid = labels > 0
    predictions = trained["rf"].model.predict(pixels[valid])
    assert set(np.unique(predictions)).issubset(set(CLASS_IDS))


def test_cnn_beats_majority_baseline_and_returns_valid_classes(
    tiny_config: PipelineConfig, trained: dict
) -> None:
    """The per-pixel CNN beats the baseline and emits only class ids 1..5."""

    val = load_split(tiny_config.cache_dir, "val")
    baseline = _majority_baseline(val["labels"])
    assert trained["cnn"].val_accuracy > baseline
    predictions = predict_tiles(trained["cnn"].model, val["features"], batch_size=8)
    assert predictions.shape == val["labels"].shape
    assert set(np.unique(predictions)).issubset(set(CLASS_IDS))


def test_feature_importance_is_a_probability_distribution(trained: dict) -> None:
    """RF feature importances sum to one across the ten features."""

    importances = trained["rf"].feature_importances
    assert importances.shape == (10,)
    assert np.isclose(importances.sum(), 1.0, atol=1e-6)
