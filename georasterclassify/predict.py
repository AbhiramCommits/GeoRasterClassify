"""Whole-scene prediction, GeoTIFF export, georeferencing checks, and polygons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from pyproj import CRS
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import shape
from shapely.ops import unary_union

from georasterclassify.archive import SceneRef, read_scene_stack
from georasterclassify.classes import (
    CLASS_COLORS,
    CLASS_IDS,
    N_CLASSES,
    PREDICTION_NODATA,
    class_name,
    color_table,
)
from georasterclassify.config import DEFAULT_BANDS, PipelineConfig
from georasterclassify.models.cnn import load_cnn_model, predict_tiles
from georasterclassify.preprocess import build_feature_stack, compute_indices


def _predict_cnn_scene(
    model: Any, features: np.ndarray, tile_size: int, batch_size: int
) -> np.ndarray:
    """Slide a non-overlapping window over the scene and stitch tile predictions."""

    channels, height, width = features.shape
    prediction = np.full((height, width), PREDICTION_NODATA, dtype=np.uint8)
    patches: list[np.ndarray] = []
    locations: list[tuple[int, int, int, int]] = []
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            patch = features[:, row : row + tile_size, col : col + tile_size]
            patch_height, patch_width = patch.shape[1], patch.shape[2]
            if not np.any(np.isfinite(patch)):
                continue
            padded = np.zeros((channels, tile_size, tile_size), dtype=np.float32)
            padded[:, :patch_height, :patch_width] = np.nan_to_num(
                patch, nan=0.0, posinf=0.0, neginf=0.0
            )
            patches.append(padded)
            locations.append((row, col, patch_height, patch_width))
    if patches:
        tile_predictions = predict_tiles(model, np.stack(patches), batch_size)
        for tile_pred, (row, col, patch_height, patch_width) in zip(
            tile_predictions, locations, strict=True
        ):
            prediction[row : row + patch_height, col : col + patch_width] = tile_pred[
                :patch_height, :patch_width
            ]
    return prediction


def predict_scene(
    model: Any,
    scene_ref: SceneRef,
    config: PipelineConfig,
    model_name: str = "rf",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classify a full scene and return ``(class_ids, profile)``.

    The stack is read on the target CRS grid, features are built exactly as in training,
    and nodata pixels are written as 255. The CNN uses non-overlapping 64-pixel windows
    (padding the right/bottom edge) so every output pixel is predicted once.
    """

    stack, profile = read_scene_stack(scene_ref, config)
    features = build_feature_stack(stack, config.bands)
    valid = np.all(np.isfinite(features), axis=0)
    prediction = np.full(features.shape[1:], PREDICTION_NODATA, dtype=np.uint8)

    if model_name == "rf":
        pixels = features.transpose(1, 2, 0).reshape(-1, features.shape[0])
        valid_flat = valid.reshape(-1)
        predicted = model.predict(pixels[valid_flat].astype(np.float32))
        flat = prediction.reshape(-1)
        flat[valid_flat] = predicted.astype(np.uint8)
        prediction = flat.reshape(prediction.shape)
    elif model_name == "cnn":
        prediction = _predict_cnn_scene(
            model, features, config.tile_size, config.cnn_batch_size
        )
        prediction[~valid] = PREDICTION_NODATA
    else:
        raise ValueError(f"unknown model_name: {model_name}")
    return prediction, profile


def write_prediction_raster(
    prediction: np.ndarray,
    profile: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write a uint8 GeoTIFF with the source CRS/transform, nodata 255, and class colours."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_profile = {
        "driver": "GTiff",
        "height": int(prediction.shape[0]),
        "width": int(prediction.shape[1]),
        "count": 1,
        "dtype": "uint8",
        "crs": profile["crs"],
        "transform": profile["transform"],
        "nodata": PREDICTION_NODATA,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 64,
        "blockysize": 64,
        "photometric": "palette",
    }
    with rasterio.open(output_path, "w", **write_profile) as dst:
        dst.write_colormap(1, color_table())
        dst.write(prediction.astype(np.uint8), 1)
        dst.set_band_description(1, "land_surface_class")
    return output_path


def verify_georeferencing(
    prediction_path: str | Path,
    source_path: str | Path,
) -> dict[str, Any]:
    """Assert the prediction has a CRS, non-identity transform, and matching bounds.

    Bounds may differ by at most one source pixel on each edge (GDAL resampling
    tolerance). Returns a JSON-friendly report and raises ``AssertionError`` on failure.
    """

    with rasterio.open(prediction_path) as pred, rasterio.open(source_path) as source:
        assert pred.crs is not None, "prediction has no CRS"
        assert pred.transform != Affine.identity(), "prediction transform is identity"
        pixel_x = abs(source.transform.a)
        pixel_y = abs(source.transform.e)
        differences = {
            "left": abs(pred.bounds.left - source.bounds.left),
            "bottom": abs(pred.bounds.bottom - source.bounds.bottom),
            "right": abs(pred.bounds.right - source.bounds.right),
            "top": abs(pred.bounds.top - source.bounds.top),
        }
        tolerance = max(pixel_x, pixel_y) + 1e-6
        for edge, difference in differences.items():
            assert difference <= tolerance, (
                f"{edge} bounds differ by {difference:.3f} m (> {tolerance:.3f} m)"
            )
        return {
            "prediction_crs": pred.crs.to_string(),
            "source_crs": source.crs.to_string() if source.crs else None,
            "transform_is_identity": pred.transform == Affine.identity(),
            "bounds_differences_m": {key: round(value, 6) for key, value in differences.items()},
            "tolerance_m": round(tolerance, 6),
            "bounds_match": True,
        }


def _area_in_square_metres(geometry: Any, crs: Any) -> float:
    """Compute polygon area in m², projecting geographic coordinates first."""

    parsed = CRS.from_user_input(crs)
    if parsed.is_projected:
        return float(geometry.area)
    projected = gpd.GeoSeries([geometry], crs=crs).to_crs("EPSG:6933").iloc[0]
    return float(projected.area)


def prediction_to_geojson(
    prediction_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Dissolve predicted pixels by class and export polygons with areas in m²."""

    records: list[dict[str, Any]] = []
    with rasterio.open(prediction_path) as src:
        prediction = src.read(1)
        mask = prediction != PREDICTION_NODATA
        geometries: dict[int, list[Any]] = {class_id: [] for class_id in CLASS_IDS}
        for geometry, value in shapes(prediction, mask=mask, transform=src.transform):
            class_id = int(value)
            if class_id in geometries:
                geometries[class_id].append(shape(geometry))
        crs = src.crs
        for class_id, parts in geometries.items():
            if not parts:
                continue
            dissolved = unary_union(parts)
            records.append(
                {
                    "class_id": class_id,
                    "class_name": class_name(class_id),
                    "area_m2": _area_in_square_metres(dissolved, crs),
                    "geometry": dissolved,
                }
            )
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    frame["class_name"] = frame["class_name"].astype(object)
    frame = frame.to_crs("EPSG:4326")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(output, driver="GeoJSON")
    summary = {
        "n_features": len(frame),
        "areas_m2": {
            row["class_name"]: round(float(row["area_m2"]), 3) for _, row in frame.iterrows()
        },
        "total_area_m2": round(float(frame["area_m2"].sum()), 3),
    }
    return summary


def _rgb_image(stack: np.ndarray, bands: list[str]) -> np.ndarray:
    """Percentile-stretch red/green/blue channels for display."""

    indices = [bands.index(name) for name in ("B04", "B03", "B02")]
    channels = []
    for index in indices:
        band = stack[index]
        finite = band[np.isfinite(band)]
        low, high = np.percentile(finite, [2, 98]) if finite.size else (0.0, 1.0)
        scaled = np.clip((band - low) / max(high - low, 1e-6), 0.0, 1.0)
        channels.append(np.nan_to_num(scaled, nan=0.0) ** 0.8)
    return np.dstack(channels)


def make_scene_overview(
    stack: np.ndarray,
    prediction: np.ndarray,
    path: str | Path,
    bands: list[str] | None = None,
    title: str | None = None,
) -> Path:
    """Save RGB, NDVI, and predicted-class panels side by side."""

    band_list = list(bands or DEFAULT_BANDS)
    rgb = _rgb_image(stack, band_list)
    ndvi = compute_indices(stack, {name: index for index, name in enumerate(band_list)})[
        "NDVI"
    ]
    colours = [CLASS_COLORS[class_id] for class_id in CLASS_IDS]
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(0.5, N_CLASSES + 1.5, 1.0), N_CLASSES)
    masked_prediction = np.ma.masked_where(prediction == PREDICTION_NODATA, prediction)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3))
    axes[0].imshow(rgb)
    axes[0].set_title("True-colour RGB (B04/B03/B02)")
    ndvi_image = axes[1].imshow(ndvi, cmap="RdYlGn", vmin=-0.6, vmax=0.9)
    axes[1].set_title("NDVI")
    fig.colorbar(ndvi_image, ax=axes[1], fraction=0.04, pad=0.03)
    axes[2].imshow(masked_prediction, cmap=cmap, norm=norm, interpolation="nearest")
    axes[2].set_title("Predicted land-surface class")
    handles = [Patch(color=CLASS_COLORS[class_id], label=class_name(class_id)) for class_id in CLASS_IDS]
    axes[2].legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def load_prediction_model(
    config: PipelineConfig, requested: str = "best"
) -> tuple[Any, str]:
    """Load ``rf``, ``cnn``, or the better model named in ``metrics.json``."""

    model_name = requested
    if requested == "best":
        metrics_path = config.out_dir / "metrics.json"
        if metrics_path.exists():
            model_name = json.loads(metrics_path.read_text()).get("best_model", "rf")
        else:
            model_name = "rf"
    if model_name == "rf":
        return joblib.load(config.models_dir / "rf.joblib"), "rf"
    if model_name == "cnn":
        return load_cnn_model(str(config.models_dir / "cnn.keras")), "cnn"
    raise ValueError(f"unknown model: {requested}")
