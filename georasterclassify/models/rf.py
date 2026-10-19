"""Random Forest per-pixel baseline."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from georasterclassify.classes import CLASS_IDS


@dataclass
class RFTrainingResult:
    """Fitted forest plus the metadata written to ``train_log.json``."""

    model: RandomForestClassifier
    feature_importances: np.ndarray
    n_train_pixels: int
    n_features: int
    val_accuracy: float
    train_seconds: float


def flatten_pixels(dataset: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``[N, C, H, W]`` tiles to ``(pixels, C)`` samples and ``(pixels,)`` labels."""

    features = np.asarray(dataset["features"])
    labels = np.asarray(dataset["labels"])
    if features.ndim != 4 or labels.ndim != 3:
        raise ValueError("expected features [N,C,H,W] and labels [N,H,W]")
    pixels = features.transpose(0, 2, 3, 1).reshape(-1, features.shape[1])
    return pixels.astype(np.float32), labels.reshape(-1).astype(np.int32)


def _balanced_subsample(
    pixels: np.ndarray,
    labels: np.ndarray,
    max_pixels_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to ``max_pixels_per_class`` valid pixels per class."""

    valid = labels > 0
    pixels = pixels[valid]
    labels = labels[valid]
    selected: list[np.ndarray] = []
    for class_id in CLASS_IDS:
        class_indices = np.flatnonzero(labels == class_id)
        if class_indices.size == 0:
            continue
        if class_indices.size > max_pixels_per_class:
            class_indices = rng.choice(class_indices, max_pixels_per_class, replace=False)
        selected.append(class_indices)
    if not selected:
        raise ValueError("no valid training pixels with class ids > 0")
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return pixels[indices], labels[indices]


def train_random_forest(
    train: Mapping[str, np.ndarray],
    val: Mapping[str, np.ndarray],
    seed: int = 42,
    n_estimators: int = 300,
    max_pixels_per_class: int = 20000,
    n_jobs: int = -1,
) -> RFTrainingResult:
    """Fit a class-balanced Random Forest on flattened per-pixel feature vectors.

    Pixels are subsampled per class for tractability. The model sees exactly the same
    ten-channel feature vectors as the CNN (six normalised bands plus four indices).
    """

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    train_pixels, train_labels = flatten_pixels(train)
    train_pixels, train_labels = _balanced_subsample(
        train_pixels, train_labels, max_pixels_per_class, rng
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=4,
        max_depth=22,
        max_features="sqrt",
    )
    model.fit(train_pixels, train_labels)
    train_seconds = time.perf_counter() - started

    val_pixels, val_labels = flatten_pixels(val)
    valid = val_labels > 0
    predictions = model.predict(val_pixels[valid])
    val_accuracy = float(np.mean(predictions == val_labels[valid]))
    return RFTrainingResult(
        model=model,
        feature_importances=model.feature_importances_.astype(np.float64),
        n_train_pixels=int(train_pixels.shape[0]),
        n_features=int(train_pixels.shape[1]),
        val_accuracy=val_accuracy,
        train_seconds=train_seconds,
    )
