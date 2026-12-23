#!/usr/bin/env python
"""Build a labelled archive of real Sentinel-2 imagery and ESA WorldCover labels.

Finds scenes with the pipeline's own STAC query (bbox, dates, cloud cover), cuts
separated square blocks out of them, and writes the same files as the synthetic
generator: one image and one label GeoTIFF per block plus ``scenes.json``.

Pixels that Sentinel-2's scene classification marks as cloud, cloud shadow or bad data
get label 0, so they are left out of training and scoring.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_bounds

from georasterclassify.archive import SceneRef, search_stac
from georasterclassify.classes import CLASS_NAMES
from georasterclassify.config import PipelineConfig

WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
WORLDCOVER_VERSIONS = {2020: "v100", 2021: "v200"}
# WorldCover code -> class id. WorldCover has no haul-road class, and snow is left out.
WORLDCOVER_CLASSES = {10: 2, 20: 2, 30: 2, 40: 2, 50: 4, 60: 3, 80: 1, 90: 2, 95: 2, 100: 2}
# Scene classification codes that hide the ground: no data, defective, cloud shadow,
# medium and high probability cloud, thin cirrus.
MASKED_SCL = (0, 1, 3, 8, 9, 10)
NODATA = -9999.0


def worldcover_url(lon: float, lat: float, year: int) -> str:
    """URL of the 3 x 3 degree WorldCover tile that holds a point."""

    west, south = 3 * math.floor(lon / 3), 3 * math.floor(lat / 3)
    tile = f"{'N' if south >= 0 else 'S'}{abs(south):02d}{'E' if west >= 0 else 'W'}{abs(west):03d}"
    version = WORLDCOVER_VERSIONS[year]
    return f"{WORLDCOVER}/{version}/{year}/map/ESA_WorldCover_10m_{year}_{version}_{tile}_Map.tif"


def map_worldcover(codes: np.ndarray) -> np.ndarray:
    """Translate WorldCover codes to class ids; anything unknown becomes 0."""

    table = np.zeros(256, dtype=np.uint8)
    for code, class_id in WORLDCOVER_CLASSES.items():
        table[code] = class_id
    return table[codes]


def block_origins(
    bbox: tuple[float, float, float, float], crs: str, block_m: float, gap_m: float
) -> list[tuple[int, int, float, float]]:
    """(row, col, left, top) of the blocks that fit in the bbox, with a gap between them."""

    to_target = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = to_target.transform(
        [bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]]
    )
    # Multiples of 60 m sit on the pixel grids of all Sentinel-2 bands.
    left = math.ceil(max(xs[0], xs[2]) / 60) * 60
    right = min(xs[1], xs[3])
    top = math.floor(min(ys[2], ys[3]) / 60) * 60
    bottom = max(ys[0], ys[1])
    step = block_m + gap_m
    n_cols = int((right - left - block_m) // step) + 1
    n_rows = int((top - bottom - block_m) // step) + 1
    return [
        (row, col, left + col * step, top - row * step)
        for row in range(n_rows)
        for col in range(n_cols)
    ]


def read_block(
    href: str, crs: str, transform: rasterio.Affine, size: int, resampling: Resampling
) -> np.ndarray:
    """Read one band of a remote raster on the block's grid."""

    with (
        rasterio.open(href) as src,
        WarpedVRT(
            src, crs=crs, transform=transform, width=size, height=size, resampling=resampling
        ) as vrt,
    ):
        return vrt.read(1)


def newest_processing(scenes: list[SceneRef]) -> list[SceneRef]:
    """Keep one version of each acquisition: the last one processed.

    Scene ids end in a version number, as in ``S2A_11SPA_20210907_1_L2A``.
    """

    latest: dict[str, SceneRef] = {}
    for scene in sorted(scenes, key=lambda s: int(s.id.split("_")[3])):
        latest["_".join(scene.id.split("_")[:3])] = scene
    return list(latest.values())


def scene_extent(scene: SceneRef, crs: str) -> tuple[float, float, float, float]:
    """Bounds of a scene's raster in the target CRS (its lon/lat box is larger)."""

    with rasterio.open(next(iter(scene.asset_hrefs.values()))) as src:
        return transform_bounds(src.crs, crs, *src.bounds)


def covering_scene(
    scenes: list[tuple[SceneRef, tuple[float, ...]]], bounds: tuple[float, ...]
) -> SceneRef | None:
    """The least cloudy scene whose raster contains the whole block."""

    inside = [
        scene
        for scene, extent in scenes
        if extent[0] <= bounds[0]
        and extent[1] <= bounds[1]
        and extent[2] >= bounds[2]
        and extent[3] >= bounds[3]
    ]
    return min(inside, key=lambda s: (s.cloud_cover, s.id)) if inside else None


def write_tif(
    path: Path, data: np.ndarray, crs: str, transform: rasterio.Affine, nodata: float
) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="deflate",
    ) as dst:
        dst.write(data)


def build_block(
    block: tuple[int, int, float, float],
    scenes: list[tuple[SceneRef, tuple[float, ...]]],
    config: PipelineConfig,
    label_year: int,
    out: Path,
) -> dict | None:
    """Download, mask and write one block; None if no scene covers it."""

    row, col, left, top = block
    size, crs = config.scene_size, config.target_crs
    transform = from_origin(left, top, config.target_resolution, config.target_resolution)
    side = size * config.target_resolution
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lons, lats = to_wgs84.transform(
        [left, left + side, left, left + side], [top, top, top - side, top - side]
    )
    bounds = (min(lons), min(lats), max(lons), max(lats))
    scene = covering_scene(scenes, (left, top - side, left + side, top))
    if scene is None:
        return None

    scl_href = scene.asset_hrefs[config.bands[0]].rsplit("/", 1)[0] + "/SCL.tif"
    bands = [
        read_block(scene.asset_hrefs[band], crs, transform, size, Resampling.bilinear)
        for band in config.bands
    ]
    image = np.stack(bands).astype(np.float32) / 10000.0
    image[:, np.any(np.stack(bands) == 0, axis=0)] = NODATA
    scl = read_block(scl_href, crs, transform, size, Resampling.nearest)

    codes = np.zeros((size, size), dtype=np.uint8)
    for lon in {3 * math.floor(x / 3) for x in lons}:
        for lat in {3 * math.floor(y / 3) for y in lats}:
            url = worldcover_url(lon, lat, label_year)
            codes = np.maximum(codes, read_block(url, crs, transform, size, Resampling.nearest))
    label = map_worldcover(codes)
    hidden = np.isin(scl, MASKED_SCL)
    label[hidden] = 0

    name = f"block_r{row}c{col}"
    write_tif(out / f"{name}.tif", image, crs, transform, NODATA)
    write_tif(out / f"{name}_label.tif", label[None], crs, transform, 0)
    write_tif(out / f"{name}_mask.tif", hidden[None].astype(np.uint8), crs, transform, 255)
    return {
        "id": name,
        "datetime": scene.datetime.isoformat(),
        "bbox_wgs84": list(bounds),
        "cloud_cover": scene.cloud_cover,
        "crs": crs,
        "width": size,
        "height": size,
        "image": f"{name}.tif",
        "label": f"{name}_label.tif",
        "sentinel2_id": scene.id,
        "masked_fraction": float(hidden.mean()),
        "class_pixels": {
            c: int((label == i + 1).sum()) for i, c in enumerate(CLASS_NAMES)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real.yaml")
    parser.add_argument("--out", default=None, help="defaults to the config's archive_dir")
    parser.add_argument("--dates", nargs=2, metavar=("START", "END"), default=None)
    parser.add_argument("--max-cloud-cover", type=float, default=None)
    parser.add_argument("--label-year", type=int, choices=sorted(WORLDCOVER_VERSIONS), default=2021)
    parser.add_argument("--blocks", nargs="+", default=None, help="only build these block ids")
    args = parser.parse_args()

    config = PipelineConfig.from_yaml(args.config)
    if args.dates:
        config.date_start, config.date_end = args.dates
    if args.max_cloud_cover is not None:
        config.max_cloud_cover = args.max_cloud_cover
    out = Path(args.out or config.archive_dir)
    out.mkdir(parents=True, exist_ok=True)

    scenes = newest_processing(search_stac(config))
    side = config.scene_size * config.target_resolution
    blocks = block_origins(config.bbox, config.target_crs, side, side)
    if args.blocks:
        blocks = [b for b in blocks if f"block_r{b[0]}c{b[1]}" in args.blocks]
    print(f"{len(scenes)} Sentinel-2 scenes, {len(blocks)} blocks")
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=4),
        ThreadPoolExecutor(8) as pool,
    ):
        extents = pool.map(lambda s: scene_extent(s, config.target_crs), scenes)
        located = list(zip(scenes, extents, strict=True))
        built = pool.map(lambda b: build_block(b, located, config, args.label_year, out), blocks)
        entries = [entry for entry in built if entry is not None]
    manifest = {
        "source_mode": f"sentinel2_worldcover{args.label_year}",
        "attribution": [
            "Contains modified Copernicus Sentinel data 2021",
            "(c) ESA WorldCover project / Contains modified Copernicus Sentinel data processed by "
            "ESA WorldCover consortium, CC BY 4.0",
        ],
        "crs": config.target_crs,
        "resolution": config.target_resolution,
        "size": config.scene_size,
        "block_gap_m": side,
        "band_order": config.bands,
        "nodata": NODATA,
        "label_nodata": 0,
        "class_names": list(CLASS_NAMES),
        "scenes": entries,
    }
    (out / "scenes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(entries)} labelled blocks to {out}")


if __name__ == "__main__":
    main()
