"""CRS handling, reprojection, alignment, and nodata preservation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import rasterio
from pyproj import Transformer

from georasterclassify.archive import read_scene_stack, search_local
from georasterclassify.config import PipelineConfig


def test_read_scene_stack_keeps_native_grid_and_masks_nodata(
    tiny_config: PipelineConfig,
) -> None:
    """Same-CRS reads preserve the source transform, shape, and NaN nodata mask."""

    scenes = search_local(tiny_config.archive_dir, tiny_config)
    stack, profile = read_scene_stack(scenes[0], tiny_config)
    with rasterio.open(next(iter(scenes[0].asset_hrefs.values()))) as src:
        assert profile["crs"] == src.crs
        assert profile["transform"] == src.transform
        assert stack.shape == (6, src.height, src.width)

    cloudy = scenes[1]
    cloudy_stack, _ = read_scene_stack(cloudy, tiny_config)
    assert np.isnan(cloudy_stack).any()
    invalid = np.any(~np.isfinite(cloudy_stack), axis=0)
    assert 0 < invalid.mean() < 0.5


def test_reprojection_to_geographic_crs_matches_scene_bounds(
    tiny_config: PipelineConfig,
) -> None:
    """Warping to EPSG:4326 yields a valid transform and expected bounds."""

    scene = search_local(tiny_config.archive_dir, tiny_config)[0]
    config = replace(tiny_config, target_crs="EPSG:4326", target_resolution=0.0001)
    stack, profile = read_scene_stack(scene, config)
    assert stack.shape[1:] == (profile["height"], profile["width"])
    assert profile["crs"] == "EPSG:4326"
    assert profile["transform"] != rasterio.Affine.identity()

    transformer = Transformer.from_crs("EPSG:32615", "EPSG:4326", always_xy=True)
    with rasterio.open(next(iter(scene.asset_hrefs.values()))) as src:
        xs, ys = transformer.transform(
            [src.bounds.left, src.bounds.right], [src.bounds.bottom, src.bounds.top]
        )
    tolerance = 2 * config.target_resolution
    assert abs(rasterio.transform.array_bounds(profile["height"], profile["width"], profile["transform"])[0] - min(xs)) <= tolerance
    assert abs(rasterio.transform.array_bounds(profile["height"], profile["width"], profile["transform"])[3] - max(ys)) <= tolerance
