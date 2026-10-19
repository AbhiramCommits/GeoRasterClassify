"""Raster preprocessing: percentile normalisation, spectral indices, and tiling.

Split policy
------------
Datasets are split **by scene**, never by tile. All tiles from a scene land in exactly
one of train/val/test, so overlapping view windows and spatially autocorrelated
neighbours cannot leak across the evaluation boundary. This is deliberately stricter
than a random tile split and is repeated in ``outputs/dataset_stats.json``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from georasterclassify.archive import SceneRef, read_scene_stack
from georasterclassify.classes import CLASS_NAMES, LABEL_NODATA, N_CLASSES
from georasterclassify.config import DEFAULT_BANDS, PipelineConfig

INDEX_NAMES = ("NDVI", "NDWI", "NDBI", "BSI")


def _index_map(bands: Sequence[str]) -> dict[str, int]:
    """Map canonical band names to channel positions."""

    return {band: index for index, band in enumerate(bands)}


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide with a small epsilon and preserve NaNs."""

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = numerator / (denominator + 1e-6)
    ratio[~np.isfinite(ratio)] = np.nan
    return np.clip(ratio, -1.0, 1.0)


def compute_indices(
    stack: np.ndarray,
    band_index_map: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute NDVI, NDWI, NDBI, and BSI from a ``[bands, H, W]`` stack.

    Formulas (all with a 1e-6 denominator guard, clipped to ``[-1, 1]``):

    * ``NDVI = (NIR - RED) / (NIR + RED)``
    * ``NDWI = (GREEN - NIR) / (GREEN + NIR)``
    * ``NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)``
    * ``BSI  = ((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))``
    """

    if stack.ndim != 3:
        raise ValueError("stack must have shape [bands, H, W]")
    index_map = band_index_map or _index_map(DEFAULT_BANDS)
    required = {"B02", "B03", "B04", "B08", "B11"}
    missing = required.difference(index_map)
    if missing:
        raise ValueError(f"band_index_map is missing {sorted(missing)}")

    blue = stack[index_map["B02"]]
    green = stack[index_map["B03"]]
    red = stack[index_map["B04"]]
    nir = stack[index_map["B08"]]
    swir1 = stack[index_map["B11"]]

    return {
        "NDVI": _safe_ratio(nir - red, nir + red),
        "NDWI": _safe_ratio(green - nir, green + nir),
        "NDBI": _safe_ratio(swir1 - nir, swir1 + nir),
        "BSI": _safe_ratio((swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue)),
    }


def normalize(stack: np.ndarray) -> np.ndarray:
    """Scale each band to ``[0, 1]`` with its 2nd/98th percentiles.

    Percentiles are computed from finite pixels only, so nodata/cloud NaNs do not drag
    the stretch. NaNs remain NaN, and a constant band becomes all zeros.
    """

    output = np.full(stack.shape, np.nan, dtype=np.float32)
    for index in range(stack.shape[0]):
        band = stack[index].astype(np.float32)
        finite = np.isfinite(band)
        if not np.any(finite):
            continue
        low, high = np.nanpercentile(band[finite], [2.0, 98.0])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            output[index][finite] = 0.0
            continue
        scaled = (band - low) / (high - low)
        output[index] = np.clip(scaled, 0.0, 1.0)
        output[index][~finite] = np.nan
    return output


def feature_names(bands: Sequence[str] | None = None) -> list[str]:
    """Return names in the exact order produced by :func:`build_feature_stack`."""

    band_list = list(bands or DEFAULT_BANDS)
    return [f"{band}_norm" for band in band_list] + list(INDEX_NAMES)


def build_feature_stack(
    stack: np.ndarray,
    bands: Sequence[str] | None = None,
) -> np.ndarray:
    """Build ``[normalised bands + 4 indices, H, W]`` float32 features.

    Indices are computed from raw reflectance (their physical definition) and then
    concatenated with the percentile-normalised bands. The resulting ten channels are
    the model inputs for both Random Forest and the CNN.
    """

    band_list = list(bands or DEFAULT_BANDS)
    if stack.shape[0] != len(band_list):
        raise ValueError(
            f"stack has {stack.shape[0]} bands but {len(band_list)} band names were given"
        )
    normalised = normalize(stack)
    indices = compute_indices(stack, _index_map(band_list))
    index_stack = np.stack([indices[name] for name in INDEX_NAMES], axis=0)
    return np.concatenate([normalised, index_stack], axis=0).astype(np.float32)


@dataclass
class TileSample:
    """One georeferenced training tile."""

    features: np.ndarray
    label_patch: np.ndarray
    majority_label: int
    window: tuple[int, int, int, int]
    transform: Affine

    @property
    def height(self) -> int:
        """Tile height in pixels."""

        return int(self.features.shape[1])

    @property
    def width(self) -> int:
        """Tile width in pixels."""

        return int(self.features.shape[2])


def tile_array(
    arr: np.ndarray,
    labels: np.ndarray,
    tile_size: int,
    stride: int,
    transform: Affine | None = None,
    max_invalid_fraction: float = 0.2,
) -> Iterator[TileSample]:
    """Yield tiles whose invalid/nodata fraction is at most ``max_invalid_fraction``.

    Invalid pixels are either non-finite features or label ``0`` (nodata/cloud). Partial
    edge tiles are skipped; the configured 512-pixel scenes tile exactly. NaN features
    inside accepted tiles are filled with 0.0 (the normalised neutral value) while the
    label patch keeps 0s so training and metrics can mask them.
    """

    if arr.ndim != 3 or labels.ndim != 2:
        raise ValueError("arr must be [C, H, W] and labels must be [H, W]")
    if arr.shape[1:] != labels.shape:
        raise ValueError("feature and label grids must have the same H/W")
    base_transform = transform or Affine.identity()
    height, width = labels.shape
    for row in range(0, height - tile_size + 1, stride):
        for col in range(0, width - tile_size + 1, stride):
            patch = arr[:, row : row + tile_size, col : col + tile_size]
            label_patch = labels[row : row + tile_size, col : col + tile_size]
            invalid = ~np.all(np.isfinite(patch), axis=0) | (label_patch == LABEL_NODATA)
            if float(invalid.mean()) > max_invalid_fraction:
                continue
            valid_labels = label_patch[label_patch != LABEL_NODATA]
            if valid_labels.size == 0:
                continue
            majority = int(np.bincount(valid_labels, minlength=N_CLASSES + 1).argmax())
            clean = patch.copy()
            clean[~np.isfinite(clean)] = 0.0
            window_transform = base_transform * Affine.translation(col, row)
            yield TileSample(
                features=clean.astype(np.float32),
                label_patch=label_patch.astype(np.uint8),
                majority_label=majority,
                window=(row, col, tile_size, tile_size),
                transform=window_transform,
            )


def _read_labels(scene_ref: SceneRef, profile: dict) -> np.ndarray:
    """Read a label raster, reprojecting with nearest-neighbour if needed."""

    if not scene_ref.label_href:
        raise ValueError(f"scene {scene_ref.id} has no label raster")
    with rasterio.open(scene_ref.label_href) as src:
        if (
            src.crs is not None
            and src.width == profile["width"]
            and src.height == profile["height"]
            and src.transform == profile["transform"]
        ):
            labels = src.read(1)
        else:
            labels = np.full(
                (profile["height"], profile["width"]), LABEL_NODATA, dtype=np.uint8
            )
            reproject(
                source=rasterio.band(src, 1),
                destination=labels,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata if src.nodata is not None else LABEL_NODATA,
                dst_transform=profile["transform"],
                dst_crs=profile["crs"],
                dst_nodata=LABEL_NODATA,
                resampling=Resampling.nearest,
            )
    labels = labels.astype(np.uint8)
    labels[labels > N_CLASSES] = LABEL_NODATA
    return labels


def split_scene_ids(
    scenes: Sequence[SceneRef], seed: int
) -> dict[str, list[str]]:
    """Deterministically partition scene ids into train/val/test (no tile leakage)."""

    ids = sorted(scene.id for scene in scenes)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_scenes = len(ids)
    if n_scenes < 3:
        raise ValueError("at least 3 scenes are required for scene-disjoint train/val/test")
    n_test = max(1, int(round(0.2 * n_scenes)))
    n_val = max(1, int(round(0.2 * n_scenes)))
    n_train = n_scenes - n_test - n_val
    if n_train < 1:
        n_train = 1
        n_val = 1
        n_test = n_scenes - 2
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def _empty_split() -> dict[str, list]:
    """Container for tiles accumulated per split."""

    return {"features": [], "labels": [], "scene_ids": [], "windows": [], "transforms": []}


def _class_counts(label_patches: Sequence[np.ndarray]) -> dict[str, int]:
    """Count valid pixels per class across label patches."""

    counts = np.zeros(N_CLASSES, dtype=np.int64)
    for patch in label_patches:
        counts += np.bincount(patch.ravel(), minlength=N_CLASSES + 1)[1 : N_CLASSES + 1]
    return {name: int(counts[index]) for index, name in enumerate(CLASS_NAMES)}


def make_datasets(
    scenes: Sequence[SceneRef],
    config: PipelineConfig,
    source_mode: str = "local_synthetic",
    fallback_reason: str | None = None,
) -> dict:
    """Read scenes, build features, tile them, and cache scene-disjoint splits.

    Writes ``data/cache/{train,val,test}.npz`` and ``outputs/dataset_stats.json`` and
    returns the stats dictionary. Scene ids never appear in more than one split.
    """

    config.ensure_dirs()
    splits = split_scene_ids(scenes, config.random_seed)
    scene_by_id = {scene.id: scene for scene in scenes}
    split_tiles = {name: _empty_split() for name in splits}
    scene_stats: dict[str, dict] = {}
    first_shape: tuple[int, ...] | None = None

    for split_name, scene_ids in splits.items():
        for scene_id in scene_ids:
            scene = scene_by_id[scene_id]
            stack, profile = read_scene_stack(scene, config)
            labels = _read_labels(scene, profile)
            features = build_feature_stack(stack, config.bands)
            if first_shape is None:
                first_shape = features.shape
            scene_tiles = 0
            for tile in tile_array(
                features,
                labels,
                config.tile_size,
                config.tile_stride,
                transform=profile["transform"],
                max_invalid_fraction=config.max_invalid_fraction,
            ):
                split_tiles[split_name]["features"].append(tile.features)
                split_tiles[split_name]["labels"].append(tile.label_patch)
                split_tiles[split_name]["scene_ids"].append(scene_id)
                split_tiles[split_name]["windows"].append(tile.window)
                split_tiles[split_name]["transforms"].append(tuple(tile.transform)[:6])
                scene_tiles += 1
            scene_stats[scene_id] = {
                "split": split_name,
                "shape": [int(stack.shape[1]), int(stack.shape[2])],
                "n_tiles": scene_tiles,
                "class_pixel_counts": _class_counts([labels]),
                "cloud_cover": scene.cloud_cover,
            }

    stats_splits: dict[str, dict] = {}
    for split_name, payload in split_tiles.items():
        if not payload["features"]:
            raise RuntimeError(f"split {split_name!r} produced no tiles")
        features = np.stack(payload["features"]).astype(np.float32)
        labels = np.stack(payload["labels"]).astype(np.uint8)
        scene_ids = np.asarray(payload["scene_ids"])
        windows = np.asarray(payload["windows"], dtype=np.int32)
        transforms = np.asarray(payload["transforms"], dtype=np.float64)
        np.savez_compressed(
            config.cache_dir / f"{split_name}.npz",
            features=features,
            labels=labels,
            scene_ids=scene_ids,
            windows=windows,
            transforms=transforms,
            feature_names=np.asarray(feature_names(config.bands)),
        )
        stats_splits[split_name] = {
            "scenes": splits[split_name],
            "n_tiles": int(features.shape[0]),
            "tile_shape": [int(features.shape[2]), int(features.shape[3])],
            "n_features": int(features.shape[1]),
            "class_pixel_counts": _class_counts(payload["labels"]),
        }

    total_counts = {
        name: sum(stats_splits[split]["class_pixel_counts"][name] for split in stats_splits)
        for name in CLASS_NAMES
    }
    stats = {
        "source_mode": source_mode,
        "fallback_reason": fallback_reason,
        "split_policy": (
            "scene-disjoint: every scene (and all of its overlapping tiles) belongs to "
            "exactly one of train/val/test"
        ),
        "n_scenes": len(scenes),
        "scene_ids": sorted(scene_by_id),
        "feature_names": feature_names(config.bands),
        "n_features": len(feature_names(config.bands)),
        "feature_stack_shape": list(first_shape) if first_shape else None,
        "tile_size": config.tile_size,
        "tile_stride": config.tile_stride,
        "crs": config.target_crs,
        "splits": stats_splits,
        "total_class_pixel_counts": total_counts,
        "scenes": scene_stats,
    }
    (config.out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    return stats
