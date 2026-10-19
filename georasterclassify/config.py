"""Typed pipeline configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


@dataclass
class PipelineConfig:
    """All knobs for archive query, preprocessing, training, and export.

    Bounding boxes are ``(minx, miny, maxx, maxy)`` in EPSG:4326. Paths are resolved
    relative to the process working directory so the CLI behaves predictably from the
    repository root.
    """

    # Study area / query
    bbox: tuple[float, float, float, float] = (-93.75, 41.92, -93.55, 42.08)
    date_start: str = "2025-06-01"
    date_end: str = "2025-06-30"
    max_cloud_cover: float = 20.0

    # Raster handling
    target_crs: str = "EPSG:32615"
    target_resolution: float = 10.0
    tile_size: int = 64
    tile_stride: int = 64
    bands: list[str] = field(default_factory=lambda: list(DEFAULT_BANDS))
    max_invalid_fraction: float = 0.2

    # Reproducibility / paths
    random_seed: int = 42
    out_dir: Path = Path("outputs")
    archive_dir: Path = Path("data/archive")
    cache_dir: Path = Path("data/cache")

    # Archive backend: auto | stac | local | s3
    archive_mode: str = "auto"
    n_scenes: int = 6
    scene_size: int = 512
    stac_url: str = "https://earth-search.aws.element84.com/v1"
    stac_collection: str = "sentinel-2-l2a"
    stac_limit: int = 10
    s3_bucket: str | None = None
    s3_prefix: str = ""

    # Models
    rf_trees: int = 300
    rf_max_pixels_per_class: int = 20000
    cnn_epochs: int = 30
    cnn_batch_size: int = 8
    cnn_patience: int = 6

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load a YAML file, ignoring unknown keys and coercing path fields."""

        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cls()
        known = {f.name for f in fields(cls)}
        for key, value in raw.items():
            if key not in known:
                continue
            if key in {"out_dir", "archive_dir", "cache_dir"}:
                value = Path(value)
            elif key == "bbox":
                value = tuple(float(v) for v in value)
            setattr(cfg, key, value)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ``ValueError`` for combinations that cannot work."""

        if len(self.bbox) != 4 or not self.bbox[0] < self.bbox[2] or not self.bbox[1] < self.bbox[3]:
            raise ValueError("bbox must be (minx, miny, maxx, maxy) with min < max")
        if self.tile_stride <= 0 or self.tile_size <= 0:
            raise ValueError("tile_size and tile_stride must be positive")
        if self.archive_mode not in {"auto", "stac", "local", "s3"}:
            raise ValueError(f"unsupported archive_mode: {self.archive_mode}")
        missing = [band for band in self.bands if band not in DEFAULT_BANDS]
        if missing:
            raise ValueError(f"unsupported bands: {missing}")

    def ensure_dirs(self) -> None:
        """Create output, archive, and cache directories if they do not exist."""

        for directory in (self.out_dir, self.archive_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for sub in ("figures", "models", "predictions"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)

    @property
    def models_dir(self) -> Path:
        """Directory holding serialized model artifacts."""

        return self.out_dir / "models"

    @property
    def figures_dir(self) -> Path:
        """Directory holding evaluation and overview figures."""

        return self.out_dir / "figures"

    @property
    def predictions_dir(self) -> Path:
        """Directory holding georeferenced prediction rasters and polygons."""

        return self.out_dir / "predictions"
