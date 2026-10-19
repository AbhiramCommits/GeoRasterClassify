"""Deterministic synthetic multispectral archive generator.

The generator writes real, georeferenced GeoTIFFs in UTM zone 15N (EPSG:32615) so the
rest of the pipeline exercises the same rasterio/GDAL paths used with Sentinel-2 COGs.
Land-surface patches are spatially correlated value noise plus explicit river, road,
field, and urban-block features. Spectral signatures are plausible reflectance values
for the six Sentinel-2 bands used by the pipeline, with within-class texture and noise.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from georasterclassify.classes import CLASS_NAMES, LABEL_NODATA, N_CLASSES

# Approximate centre of the study area in central Iowa (UTM 15N).
_CENTRE_LON = -93.65
_CENTRE_LAT = 42.0
_CRS = "EPSG:32615"
_RESOLUTION = 10.0
_NODATA = -9999.0

# Reflectance signatures for B02, B03, B04, B08, B11, B12.
_SIGNATURES: dict[int, tuple[float, ...]] = {
    1: (0.055, 0.045, 0.035, 0.015, 0.010, 0.006),  # water
    2: (0.035, 0.075, 0.045, 0.400, 0.200, 0.090),  # vegetation
    3: (0.110, 0.150, 0.210, 0.270, 0.330, 0.360),  # bare earth
    4: (0.130, 0.145, 0.165, 0.190, 0.300, 0.340),  # built-up
    5: (0.150, 0.170, 0.200, 0.230, 0.340, 0.370),  # haul road
}


def _value_noise(rng: np.random.Generator, size: int, cells: int) -> np.ndarray:
    """Bilinearly upsample a small random grid to a smooth ``size x size`` field."""

    grid = rng.random((cells + 1, cells + 1), dtype=np.float32)
    coords = np.linspace(0.0, cells, size, dtype=np.float32)
    x0 = np.floor(coords).astype(int).clip(0, cells - 1)
    y0 = x0
    fx = (coords - x0)[:, None]
    fy = (coords - y0)[:, None]
    top = grid[y0][:, x0] * (1 - fx) + grid[y0][:, x0 + 1] * fx
    bottom = grid[y0 + 1][:, x0] * (1 - fx) + grid[y0 + 1][:, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _standardise(field: np.ndarray) -> np.ndarray:
    """Centre and scale a field to zero mean and unit variance."""

    return (field - field.mean()) / (field.std() + 1e-6)


def _generate_labels(rng: np.random.Generator, size: int) -> np.ndarray:
    """Create a 5-class label raster with coherent regions and thin linear features."""

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    scores = np.empty((N_CLASSES, size, size), dtype=np.float32)
    for index in range(N_CLASSES):
        scores[index] = (
            1.10 * _standardise(_value_noise(rng, size, 4))
            + 0.55 * _standardise(_value_noise(rng, size, 9))
            + 0.20 * _standardise(_value_noise(rng, size, 18))
        )
    # Prior weights make vegetation common and water rare outside the river.
    scores[0] -= 1.4
    scores[1] += 0.30
    scores[3] -= 0.20
    scores[4] -= 2.00

    phase = rng.uniform(0, 2 * np.pi)
    river_x = size * (
        0.26
        + 0.10 * np.sin(2 * np.pi * yy / size * 1.25 + phase)
        + 0.035 * np.sin(2 * np.pi * yy / size * 3.4 + phase * 0.6)
    )
    river_distance = np.abs(xx - river_x)
    river_width = max(4.0, size * 0.018)
    scores[0] += 6.0 * np.exp(-((river_distance / (river_width * 1.5)) ** 2))

    # Rectangular agricultural fields favour bare earth in the north-west.
    fields = (
        (xx > 0.06 * size)
        & (xx < 0.48 * size)
        & (yy > 0.08 * size)
        & (yy < 0.42 * size)
    )
    scores[2] += 0.85 * fields

    # Dense urban blocks in the south-east, separated by a street grid.
    urban = (
        (xx > 0.55 * size)
        & (xx < 0.92 * size)
        & (yy > 0.55 * size)
        & (yy < 0.90 * size)
    )
    block = ((xx.astype(int) // max(8, size // 28)) % 3 != 0) & (
        (yy.astype(int) // max(8, size // 28)) % 3 != 0
    )
    scores[3] += 1.9 * urban

    labels = np.argmax(scores, axis=0).astype(np.uint8) + 1

    # Guarantee the narrow classes: river core, haul roads, and urban blocks.
    labels[river_distance < river_width] = 1
    labels[urban & block] = 4
    for road in range(2):
        road_phase = rng.uniform(0, 2 * np.pi)
        road_y = size * (
            0.18 + 0.30 * road
            + 0.06 * np.sin(2 * np.pi * xx / size * (1.6 + road) + road_phase)
        )
        labels[np.abs(yy - road_y) < max(1.5, size / 300)] = 5
    return labels


def _cloud_mask(rng: np.random.Generator, size: int) -> np.ndarray:
    """Return an elliptical cloud mask covering a few percent of the scene."""

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    mask = np.zeros((size, size), dtype=bool)
    for _ in range(int(rng.integers(1, 3))):
        cx, cy = rng.uniform(0.15, 0.85, size=2) * size
        rx, ry = rng.uniform(0.05, 0.12, size=2) * size
        mask |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    return mask


def _reflectance(
    rng: np.random.Generator,
    labels: np.ndarray,
    cloud_mask: np.ndarray,
) -> np.ndarray:
    """Render six reflectance bands from class signatures plus texture and noise."""

    size = labels.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    illumination = 1.0 + 0.05 * (xx / size - 0.5) + 0.03 * (yy / size - 0.5)
    bands = np.empty((6, size, size), dtype=np.float32)
    for band_index in range(6):
        image = np.zeros((size, size), dtype=np.float32)
        texture = 0.90 + 0.20 * _value_noise(rng, size, max(6, size // 24))
        for class_id, signature in _SIGNATURES.items():
            mask = labels == class_id
            image[mask] = signature[band_index] * texture[mask] * illumination[mask]
        image += rng.normal(0.0, 0.004, size=(size, size)).astype(np.float32)
        np.clip(image, 0.001, 0.90, out=image)
        bands[band_index] = image
    bands[:, cloud_mask] = _NODATA
    return bands


def _scene_bounds_wgs84(transform: rasterio.Affine, width: int, height: int) -> list[float]:
    """Return a WGS84 bounding box for a UTM raster footprint."""

    transformer = Transformer.from_crs(_CRS, "EPSG:4326", always_xy=True)
    corners_x = [transform.c, transform.c + width * transform.a]
    corners_y = [transform.f + height * transform.e, transform.f]
    corners = [
        transformer.transform(x, y)
        for x in corners_x
        for y in corners_y
    ]
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    return [min(lons), min(lats), max(lons), max(lats)]


def make_synthetic_archive(
    out_dir: str | Path,
    n_scenes: int = 6,
    size: int = 512,
    seed: int = 42,
) -> dict:
    """Generate ``n_scenes`` image/label pairs plus ``scenes.json``.

    Returns the manifest dictionary. The same seed always produces identical rasters and
    metadata. Cloud-covered pixels are written as image nodata and label 0 so downstream
    tiling exercises nodata filtering.
    """

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    centre = Transformer.from_crs("EPSG:4326", _CRS, always_xy=True).transform(
        _CENTRE_LON, _CENTRE_LAT
    )
    base_datetime = datetime(2025, 6, 1, 10, 30, tzinfo=UTC)
    scenes: list[dict] = []

    for index in range(n_scenes):
        scene_rng = np.random.default_rng(seed + index * 101)
        labels = _generate_labels(scene_rng, size)
        cloud_mask = np.zeros_like(labels, dtype=bool)
        if index % 2 == 1:
            cloud_mask = _cloud_mask(scene_rng, size)
            labels[cloud_mask] = LABEL_NODATA
        bands = _reflectance(scene_rng, labels, cloud_mask)

        offset_x = scene_rng.uniform(-800.0, 800.0)
        offset_y = scene_rng.uniform(-800.0, 800.0)
        origin_x = centre[0] + offset_x - size * _RESOLUTION / 2
        origin_y = centre[1] + offset_y + size * _RESOLUTION / 2
        transform = from_origin(origin_x, origin_y, _RESOLUTION, _RESOLUTION)

        scene_id = f"scene_{index:03d}"
        image_name = f"{scene_id}.tif"
        label_name = f"{scene_id}_label.tif"
        image_path = out_path / image_name
        label_path = out_path / label_name

        profile = {
            "driver": "GTiff",
            "height": size,
            "width": size,
            "count": 6,
            "dtype": "float32",
            "crs": _CRS,
            "transform": transform,
            "nodata": _NODATA,
            "compress": "deflate",
            "predictor": 3,
            "tiled": True,
            "blockxsize": 64,
            "blockysize": 64,
        }
        with rasterio.open(image_path, "w", **profile) as dst:
            dst.write(bands.astype(np.float32))
            dst.set_band_description(1, "B02")
            dst.set_band_description(2, "B03")
            dst.set_band_description(3, "B04")
            dst.set_band_description(4, "B08")
            dst.set_band_description(5, "B11")
            dst.set_band_description(6, "B12")

        label_profile = dict(profile)
        label_profile.update(count=1, dtype="uint8", nodata=LABEL_NODATA, predictor=1)
        with rasterio.open(label_path, "w", **label_profile) as dst:
            dst.write(labels[np.newaxis, :, :].astype(np.uint8))

        cloud_cover = round(100.0 * float(cloud_mask.mean()), 2)
        scenes.append(
            {
                "id": scene_id,
                "datetime": (base_datetime + timedelta(days=5 * index)).isoformat(),
                "bbox_wgs84": _scene_bounds_wgs84(transform, size, size),
                "cloud_cover": cloud_cover,
                "crs": _CRS,
                "width": size,
                "height": size,
                "resolution": _RESOLUTION,
                "transform": list(transform)[:6],
                "image": image_name,
                "label": label_name,
                "band_order": ["B02", "B03", "B04", "B08", "B11", "B12"],
                "nodata": _NODATA,
                "label_nodata": LABEL_NODATA,
            }
        )

    manifest = {
        "generator": "georasterclassify.synth",
        "seed": seed,
        "crs": _CRS,
        "resolution": _RESOLUTION,
        "n_scenes": n_scenes,
        "size": size,
        "band_order": ["B02", "B03", "B04", "B08", "B11", "B12"],
        "nodata": _NODATA,
        "label_nodata": LABEL_NODATA,
        "class_names": list(CLASS_NAMES),
        "scenes": scenes,
    }
    (out_path / "scenes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
