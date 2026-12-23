"""Multi-backend archive access and CRS-aware band stacking.

Three backends implement the same :class:`SceneRef` interface:

* ``stac``  - Sentinel-2 L2A COGs via the Earth Search STAC API and ``/vsicurl``.
* ``s3``    - an S3-compatible bucket of COGs with per-scene JSON sidecars.
* ``local`` - the deterministic synthetic GeoTIFF archive (``scenes.json``).

``auto`` tries STAC first and falls back to the local labelled archive on any failure.
STAC scenes are unlabelled, so supervised commands request labelled scenes explicitly and
the fallback reason is recorded in ``outputs/query_report.json``.

The S3 sidecar contract is a JSON object with ``id``, ``datetime``, ``bbox_wgs84``,
``cloud_cover``, ``crs``, ``image`` (or ``assets`` mapping band names to keys), and
optionally ``label`` and ``band_order``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from shapely.geometry import box

from georasterclassify.config import PipelineConfig
from georasterclassify.synth import make_synthetic_archive

LOGGER = logging.getLogger(__name__)

STAC_BAND_ASSETS = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir",
    "B11": "swir16",
    "B12": "swir22",
}
_WGS84 = "EPSG:4326"


@dataclass
class SceneRef:
    """A single queryable raster scene and the assets needed to read it."""

    id: str
    datetime: datetime
    bbox_wgs84: tuple[float, float, float, float]
    cloud_cover: float
    crs: str | None
    asset_hrefs: dict[str, str]
    band_indices: dict[str, int] = field(default_factory=dict)
    label_href: str | None = None
    source: str = "local"
    width: int | None = None
    height: int | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the scene."""

        payload = asdict(self)
        payload["datetime"] = self.datetime.isoformat()
        payload["bbox_wgs84"] = list(self.bbox_wgs84)
        return payload


@dataclass
class QueryResult:
    """Scenes plus provenance describing which backend actually answered."""

    scenes: list[SceneRef]
    source_mode: str
    fallback_reason: str | None = None
    stac_error: str | None = None


def _parse_datetime(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp, normalising a trailing ``Z``."""

    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _within_filters(scene: SceneRef, config: PipelineConfig) -> bool:
    """Apply bbox, date, and cloud-cover filters to a scene reference."""

    scene_box = box(*scene.bbox_wgs84)
    if not scene_box.intersects(box(*config.bbox)):
        return False
    if scene.cloud_cover > config.max_cloud_cover:
        return False
    scene_day = scene.datetime.date()
    return date.fromisoformat(config.date_start) <= scene_day <= date.fromisoformat(config.date_end)


def load_manifest(archive_dir: str | Path) -> dict[str, Any]:
    """Read ``scenes.json`` from an archive directory."""

    manifest_path = Path(archive_dir) / "scenes.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"archive manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text())


def local_scene_refs(archive_dir: str | Path) -> list[SceneRef]:
    """Convert every local manifest entry into a :class:`SceneRef`."""

    manifest = load_manifest(archive_dir)
    archive = Path(archive_dir).resolve()
    refs: list[SceneRef] = []
    for entry in manifest["scenes"]:
        image_path = archive / entry["image"]
        band_order = entry.get("band_order", manifest["band_order"])
        asset_hrefs = {band: str(image_path) for band in band_order}
        band_indices = {band: index + 1 for index, band in enumerate(band_order)}
        label_href = str(archive / entry["label"]) if entry.get("label") else None
        refs.append(
            SceneRef(
                id=entry["id"],
                datetime=_parse_datetime(entry["datetime"]),
                bbox_wgs84=tuple(entry["bbox_wgs84"]),
                cloud_cover=float(entry["cloud_cover"]),
                crs=entry.get("crs"),
                asset_hrefs=asset_hrefs,
                band_indices=band_indices,
                label_href=label_href,
                source="local",
                width=entry.get("width"),
                height=entry.get("height"),
            )
        )
    return refs


def search_local(archive_dir: str | Path, config: PipelineConfig) -> list[SceneRef]:
    """Return local scenes matching the configured bbox, dates, and cloud limit."""

    return [scene for scene in local_scene_refs(archive_dir) if _within_filters(scene, config)]


def search_stac(config: PipelineConfig) -> list[SceneRef]:
    """Query Earth Search (or ``config.stac_url``) for Sentinel-2 L2A COG scenes.

    Raises any network/STAC exception to the caller; ``auto`` mode catches it and falls
    back. Assets are accessed lazily over ``/vsicurl`` by :func:`read_scene_stack`.
    """

    from pystac_client import Client

    client = Client.open(config.stac_url)
    search = client.search(
        collections=[config.stac_collection],
        bbox=list(config.bbox),
        datetime=f"{config.date_start}/{config.date_end}",
        query={"eo:cloud_cover": {"lt": config.max_cloud_cover}},
        max_items=config.stac_limit,
    )
    scenes: list[SceneRef] = []
    for item in search.items():
        asset_hrefs: dict[str, str] = {}
        for band in config.bands:
            key = STAC_BAND_ASSETS.get(band)
            if key is None or key not in item.assets:
                continue
            asset_hrefs[band] = item.assets[key].href
        if len(asset_hrefs) != len(config.bands):
            LOGGER.warning("Skipping %s: missing required band assets", item.id)
            continue
        crs = item.properties.get("proj:code") or item.properties.get("proj:epsg")
        if isinstance(crs, int):
            crs = f"EPSG:{crs}"
        scenes.append(
            SceneRef(
                id=item.id,
                datetime=_parse_datetime(item.datetime),
                bbox_wgs84=tuple(item.bbox),
                cloud_cover=float(item.properties.get("eo:cloud_cover", 0.0)),
                crs=crs,
                asset_hrefs=asset_hrefs,
                band_indices={band: 1 for band in asset_hrefs},
                label_href=None,
                source="stac",
                width=None,
                height=None,
            )
        )
    scenes.sort(key=lambda scene: scene.datetime)
    return scenes


def _s3_client() -> Any:
    """Create a boto3 S3 client using the standard credential chain."""

    import boto3

    return boto3.client("s3")


def search_s3(bucket: str, prefix: str, config: PipelineConfig) -> list[SceneRef]:
    """List COG sidecars in an S3-compatible bucket and return matching scenes."""

    client = _s3_client()
    paginator = client.get_paginator("list_objects_v2")
    scenes: list[SceneRef] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".json") or key.endswith("scenes.json"):
                continue
            meta = json.loads(client.get_object(Bucket=bucket, Key=key)["Body"].read())
            base = key.rsplit("/", 1)[0]
            if "assets" in meta:
                asset_hrefs = {
                    band: f"s3://{bucket}/{base}/{path}" for band, path in meta["assets"].items()
                }
            else:
                image_key = meta.get("image", base + "/image.tif")
                if not image_key.startswith("s3://"):
                    image_key = f"s3://{bucket}/{image_key}"
                asset_hrefs = {band: image_key for band in meta.get("band_order", config.bands)}
            band_order = meta.get("band_order", config.bands)
            scene = SceneRef(
                id=meta["id"],
                datetime=_parse_datetime(meta["datetime"]),
                bbox_wgs84=tuple(meta["bbox_wgs84"]),
                cloud_cover=float(meta.get("cloud_cover", 0.0)),
                crs=meta.get("crs"),
                asset_hrefs=asset_hrefs,
                band_indices={band: index + 1 for index, band in enumerate(band_order)},
                label_href=meta.get("label"),
                source="s3",
                width=meta.get("width"),
                height=meta.get("height"),
            )
            if _within_filters(scene, config):
                scenes.append(scene)
    scenes.sort(key=lambda scene: scene.datetime)
    return scenes


def _s3_location(config: PipelineConfig) -> tuple[str, str]:
    """Resolve bucket/prefix from config, allowing ``GRC_ARCHIVE_S3=bucket/prefix``."""

    bucket = config.s3_bucket
    prefix = config.s3_prefix
    env_value = os.environ.get("GRC_ARCHIVE_S3")
    if env_value:
        bucket, _, env_prefix = env_value.partition("/")
        prefix = env_prefix or prefix
    if not bucket:
        raise ValueError("S3 backend selected but no bucket is configured (GRC_ARCHIVE_S3)")
    return bucket, prefix


def query_scenes(config: PipelineConfig, require_labels: bool = False) -> QueryResult:
    """Query the configured backend, with automatic STAC-to-local fallback.

    ``require_labels=True`` is used by supervised commands: STAC Sentinel-2 scenes have
    no land-surface labels, so the function records that reason and uses the labelled
    local archive instead of pretending an unlabelled scene can be trained on.
    """

    mode = config.archive_mode
    if mode == "local":
        source = load_manifest(config.archive_dir).get("source_mode", "local_synthetic")
        return QueryResult(search_local(config.archive_dir, config), source)
    if mode == "s3":
        bucket, prefix = _s3_location(config)
        return QueryResult(search_s3(bucket, prefix, config), "s3")
    if mode == "stac":
        return QueryResult(search_stac(config), "stac")

    stac_error: str | None = None
    fallback_reason: str | None = None
    try:
        stac_scenes = search_stac(config)
        if stac_scenes:
            if require_labels:
                fallback_reason = (
                    "STAC Sentinel-2 L2A scenes carry no land-surface labels; "
                    "using the labelled local synthetic archive"
                )
            else:
                return QueryResult(stac_scenes, "stac")
        else:
            fallback_reason = "STAC returned no scenes for the configured filters"
    except Exception as exc:  # noqa: BLE001 - network backends fail in many ways
        stac_error = f"{type(exc).__name__}: {exc}"
        fallback_reason = "STAC query failed; using the labelled local synthetic archive"
        LOGGER.warning("STAC query failed (%s); falling back to local archive", stac_error)

    # Guarantee a labelled local archive exists for a reproducible offline run.
    if not (Path(config.archive_dir) / "scenes.json").exists():
        LOGGER.warning("Local archive missing; generating a deterministic synthetic archive")
        make_synthetic_archive(
            config.archive_dir, config.n_scenes, config.scene_size, config.random_seed
        )
    return QueryResult(
        search_local(config.archive_dir, config),
        "local_synthetic",
        fallback_reason=fallback_reason,
        stac_error=stac_error,
    )


def _source_window(
    src: rasterio.DatasetReader,
    bounds_wgs84: tuple[float, float, float, float],
) -> Window:
    """Compute the source pixel window covering a WGS84 bbox."""

    transformer = Transformer.from_crs(_WGS84, src.crs, always_xy=True)
    xs, ys = transformer.transform(
        [bounds_wgs84[0], bounds_wgs84[2]], [bounds_wgs84[1], bounds_wgs84[3]]
    )
    window = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform)
    window = window.round_offsets().round_lengths()
    return window.intersection(Window(0, 0, src.width, src.height))


def _destination_grid(
    bounds_wgs84: tuple[float, float, float, float],
    target_crs: str,
    resolution: float,
) -> tuple[rasterio.Affine, int, int]:
    """Build an aligned destination grid in the target CRS."""

    transformer = Transformer.from_crs(_WGS84, target_crs, always_xy=True)
    xs, ys = transformer.transform(
        [bounds_wgs84[0], bounds_wgs84[2]], [bounds_wgs84[1], bounds_wgs84[3]]
    )
    left = np.floor(min(xs) / resolution) * resolution
    right = np.ceil(max(xs) / resolution) * resolution
    bottom = np.floor(min(ys) / resolution) * resolution
    top = np.ceil(max(ys) / resolution) * resolution
    width = max(1, int(round((right - left) / resolution)))
    height = max(1, int(round((top - bottom) / resolution)))
    return from_origin(left, top, resolution, resolution), width, height


def _read_band(
    scene_ref: SceneRef,
    band: str,
    bounds_wgs84: tuple[float, float, float, float],
    dst_transform: rasterio.Affine,
    dst_crs: str,
    shape: tuple[int, int],
) -> np.ndarray:
    """Read one band window, scale integer reflectance, and reproject it onto the grid."""

    href = scene_ref.asset_hrefs[band]
    band_index = scene_ref.band_indices.get(band, 1)
    with rasterio.open(href) as src:
        window = _source_window(src, bounds_wgs84)
        data = src.read(band_index, window=window)
        src_transform = src.window_transform(window)
        src_crs = src.crs
        source_dtype = src.dtypes[band_index - 1]
        src_nodata = src.nodata
    if src_nodata is not None:
        data = np.where(data == src_nodata, np.nan, data)
    data = data.astype(np.float32)
    if source_dtype.startswith("uint"):
        data = data / 10000.0
    destination = np.full(shape, np.nan, dtype=np.float32)
    reproject(
        source=data,
        destination=destination,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return destination


def _reference_grid(
    scene_ref: SceneRef,
    bounds_wgs84: tuple[float, float, float, float],
    config: PipelineConfig,
) -> tuple[rasterio.Affine, int, int]:
    """Build the common destination grid from the reference band window.

    When the source is already in the target CRS the grid keeps the native window
    bounds and resolution, avoiding a lossy WGS84 round-trip. Otherwise the bounds are
    transformed and snapped outwards to the requested resolution.
    """

    first_band = config.bands[0]
    href = scene_ref.asset_hrefs[first_band]
    with rasterio.open(href) as src:
        if src.crs is not None:
            window = _source_window(src, bounds_wgs84)
            same_crs = src.crs.to_string() == rasterio.crs.CRS.from_user_input(
                config.target_crs
            ).to_string()
            if same_crs:
                native_transform = src.window_transform(window)
                native_res = abs(native_transform.a)
                if np.isclose(native_res, config.target_resolution):
                    return native_transform, int(window.width), int(window.height)
                left, bottom, right, top = src.window_bounds(window)
                width = max(1, int(round((right - left) / config.target_resolution)))
                height = max(1, int(round((top - bottom) / config.target_resolution)))
                return (
                    from_origin(left, top, config.target_resolution, config.target_resolution),
                    width,
                    height,
                )
    return _destination_grid(bounds_wgs84, config.target_crs, config.target_resolution)


def read_scene_stack(
    scene_ref: SceneRef,
    config: PipelineConfig,
    bounds_wgs84: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read aligned bands as ``[bands, H, W]`` float32 with NaNs for nodata.

    Local scenes are read in full. Remote scenes are read only for the configured bbox
    (or an explicit ``bounds_wgs84``), which keeps HTTP Range requests small. Every band
    is resampled onto one target-CRS grid at ``config.target_resolution``; pixels missing
    in any band are masked to NaN across the whole stack.
    """

    if bounds_wgs84 is None:
        if scene_ref.source == "local":
            bounds_wgs84 = scene_ref.bbox_wgs84
        else:
            bounds_wgs84 = _intersect_bounds(scene_ref.bbox_wgs84, config.bbox)
    dst_transform, width, height = _reference_grid(scene_ref, tuple(bounds_wgs84), config)
    stack = np.full((len(config.bands), height, width), np.nan, dtype=np.float32)
    for index, band in enumerate(config.bands):
        stack[index] = _read_band(
            scene_ref, band, tuple(bounds_wgs84), dst_transform, config.target_crs, (height, width)
        )
    valid = np.all(np.isfinite(stack), axis=0)
    stack[:, ~valid] = np.nan
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(config.bands),
        "dtype": "float32",
        "crs": config.target_crs,
        "transform": dst_transform,
        "nodata": np.nan,
    }
    return stack, profile


def _intersect_bounds(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Intersect two WGS84 bounding boxes, falling back to the first if disjoint."""

    minx = max(first[0], second[0])
    miny = max(first[1], second[1])
    maxx = min(first[2], second[2])
    maxy = min(first[3], second[3])
    if minx >= maxx or miny >= maxy:
        return first
    return (minx, miny, maxx, maxy)


def scene_shape(scene_ref: SceneRef) -> tuple[int, int, int] | None:
    """Return ``(width, height, band_count)`` by reading only the raster header."""

    if scene_ref.width and scene_ref.height:
        return scene_ref.width, scene_ref.height, len(scene_ref.asset_hrefs)
    try:
        first_band = next(iter(scene_ref.asset_hrefs.values()))
        with rasterio.open(first_band) as src:
            return src.width, src.height, src.count
    except Exception as exc:  # noqa: BLE001 - header reads can fail on flaky networks
        LOGGER.warning("Could not read header for %s: %s", scene_ref.id, exc)
        return None
