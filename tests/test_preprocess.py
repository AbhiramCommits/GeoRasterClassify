"""Spectral indices, normalisation, tiling geometry, and leakage guards."""

from __future__ import annotations

import numpy as np
from rasterio.transform import Affine, from_origin

from georasterclassify.classes import CLASS_IDS
from georasterclassify.config import PipelineConfig
from georasterclassify.preprocess import (
    build_feature_stack,
    compute_indices,
    normalize,
    split_scene_ids,
    tile_array,
)


def _known_stack() -> np.ndarray:
    """Two pixels with hand-computable spectral values."""

    stack = np.zeros((6, 2, 2), dtype=np.float32)
    stack[0] = 0.10  # blue
    stack[1] = 0.20  # green
    stack[2] = 0.15  # red
    stack[3] = 0.45  # nir
    stack[4] = 0.30  # swir1
    stack[5] = 0.25  # swir2
    return stack


def test_ndvi_matches_hand_computation() -> None:
    """NDVI, NDWI, and NDBI equal their textbook formulas on known pixels."""

    stack = _known_stack()
    indices = compute_indices(stack)
    expected_ndvi = (0.45 - 0.15) / (0.45 + 0.15)
    expected_ndwi = (0.20 - 0.45) / (0.20 + 0.45)
    expected_ndbi = (0.30 - 0.45) / (0.30 + 0.45)
    assert np.allclose(indices["NDVI"], expected_ndvi)
    assert np.allclose(indices["NDWI"], expected_ndwi)
    assert np.allclose(indices["NDBI"], expected_ndbi)
    assert np.all(np.abs(indices["BSI"]) <= 1.0)


def test_safe_divide_preserves_nan_and_clips() -> None:
    """Zero denominators and NaNs do not crash or escape [-1, 1]."""

    stack = _known_stack()
    stack[:, 0, 0] = 0.0
    stack[:, 1, 1] = np.nan
    indices = compute_indices(stack)
    assert np.isnan(indices["NDVI"][1, 1])
    assert np.all(indices["NDVI"][np.isfinite(indices["NDVI"])] <= 1.0)


def test_normalization_bounds_and_nan_preservation() -> None:
    """Percentile scaling produces [0, 1] finite values and keeps NaNs."""

    stack = _known_stack()
    stack[0, 0, 0] = 100.0  # outlier should be clipped
    stack[1, 0, 1] = np.nan
    normalised = normalize(stack)
    finite = np.isfinite(normalised)
    assert normalised[finite].min() >= 0.0
    assert normalised[finite].max() <= 1.0
    assert np.isnan(normalised[1, 0, 1])


def test_feature_stack_has_normalized_bands_and_four_indices() -> None:
    """Feature stacks are ten channels with indices last."""

    features = build_feature_stack(_known_stack())
    assert features.shape == (10, 2, 2)
    assert np.nanmax(features[:6]) <= 1.0
    assert np.nanmin(features[:6]) >= 0.0


def test_tiling_shapes_stride_and_invalid_skipping() -> None:
    """Tiles have the requested shape, stride, transform, and nodata rejection."""

    features = np.ones((10, 64, 64), dtype=np.float32)
    labels = np.ones((64, 64), dtype=np.uint8)
    transform = from_origin(500000, 4650000, 10, 10)
    tiles = list(tile_array(features, labels, 32, 16, transform=transform))
    assert len(tiles) == 9
    assert all(tile.features.shape == (10, 32, 32) for tile in tiles)
    assert all(tile.label_patch.shape == (32, 32) for tile in tiles)
    assert tiles[0].window == (0, 0, 32, 32)
    assert tiles[1].window == (0, 16, 32, 32)
    assert tiles[1].transform == transform * Affine.translation(16, 0)

    masked = np.zeros((64, 64), dtype=np.uint8)
    assert list(tile_array(features, masked, 32, 32, transform=transform)) == []


def test_scene_splits_are_disjoint(prepared: dict, tiny_config: PipelineConfig) -> None:
    """No scene id appears in more than one split (leakage guard)."""

    splits = prepared["splits"]
    scene_sets = {name: set(values["scenes"]) for name, values in splits.items()}
    assert scene_sets["train"].isdisjoint(scene_sets["val"])
    assert scene_sets["train"].isdisjoint(scene_sets["test"])
    assert scene_sets["val"].isdisjoint(scene_sets["test"])
    assert len(set().union(*scene_sets.values())) == tiny_config.n_scenes

    train_ids = np.load(tiny_config.cache_dir / "train.npz")["scene_ids"]
    test_ids = np.load(tiny_config.cache_dir / "test.npz")["scene_ids"]
    assert set(train_ids.tolist()).isdisjoint(set(test_ids.tolist()))
    assert set(np.unique(train_ids).tolist()).issubset(scene_sets["train"])
    assert set(np.unique(test_ids).tolist()).issubset(scene_sets["test"])


def test_split_is_deterministic() -> None:
    """The same seed and ids always produce the same partition."""

    from types import SimpleNamespace

    scenes = [SimpleNamespace(id=f"scene_{index:03d}") for index in range(6)]
    assert split_scene_ids(scenes, 42) == split_scene_ids(scenes, 42)
    assert set(CLASS_IDS) == {1, 2, 3, 4, 5}
