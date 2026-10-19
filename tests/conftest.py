"""Shared offline fixtures built from a small deterministic synthetic archive."""

from __future__ import annotations

from dataclasses import replace

import pytest

from georasterclassify.archive import search_local
from georasterclassify.config import PipelineConfig
from georasterclassify.models.cnn import train_cnn
from georasterclassify.models.rf import train_random_forest
from georasterclassify.preprocess import make_datasets
from georasterclassify.synth import make_synthetic_archive
from georasterclassify.train import load_split


@pytest.fixture(scope="session")
def tiny_config(tmp_path_factory: pytest.TempPathFactory) -> PipelineConfig:
    """Build a 4-scene, 128-pixel archive plus a matching pipeline config."""

    base = tmp_path_factory.mktemp("georasterclassify")
    config = PipelineConfig(
        bbox=(-93.70, 41.96, -93.60, 42.04),
        date_start="2025-06-01",
        date_end="2025-06-30",
        max_cloud_cover=100.0,
        target_crs="EPSG:32615",
        target_resolution=10.0,
        tile_size=32,
        tile_stride=32,
        random_seed=42,
        out_dir=base / "outputs",
        archive_dir=base / "archive",
        cache_dir=base / "cache",
        archive_mode="local",
        n_scenes=4,
        scene_size=128,
        rf_trees=20,
        rf_max_pixels_per_class=400,
        cnn_epochs=5,
        cnn_batch_size=8,
        cnn_patience=5,
    )
    config.ensure_dirs()
    make_synthetic_archive(config.archive_dir, n_scenes=4, size=128, seed=42)
    return config


@pytest.fixture(scope="session")
def prepared(tiny_config: PipelineConfig) -> dict:
    """Tile the tiny archive into scene-disjoint caches once per test session."""

    scenes = search_local(tiny_config.archive_dir, tiny_config)
    return make_datasets(scenes, tiny_config, source_mode="local_synthetic")


@pytest.fixture(scope="session")
def trained(tiny_config: PipelineConfig, prepared: dict) -> dict:
    """Train a small RF and a 2-epoch CNN once for model and predict tests."""

    assert prepared["splits"]["train"]["n_tiles"] > 0
    train = load_split(tiny_config.cache_dir, "train")
    val = load_split(tiny_config.cache_dir, "val")
    rf = train_random_forest(
        train,
        val,
        seed=tiny_config.random_seed,
        n_estimators=tiny_config.rf_trees,
        max_pixels_per_class=tiny_config.rf_max_pixels_per_class,
    )
    cnn = train_cnn(train, val, tiny_config)
    return {"rf": rf, "cnn": cnn}


@pytest.fixture
def local_config(tiny_config: PipelineConfig) -> PipelineConfig:
    """A copy of the tiny config that tests may mutate safely."""

    return replace(tiny_config)
