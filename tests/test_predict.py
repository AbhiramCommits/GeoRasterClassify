"""Prediction raster, georeferencing, and polygon-area checks."""

from __future__ import annotations

import numpy as np
import rasterio

from georasterclassify.archive import search_local
from georasterclassify.classes import PREDICTION_NODATA
from georasterclassify.config import PipelineConfig
from georasterclassify.predict import (
    predict_scene,
    prediction_to_geojson,
    verify_georeferencing,
    write_prediction_raster,
)


def test_prediction_raster_is_georeferenced(
    tiny_config: PipelineConfig, trained: dict, tmp_path
) -> None:
    """The GeoTIFF keeps the source CRS/transform, uint8 dtype, and nodata 255."""

    scene = search_local(tiny_config.archive_dir, tiny_config)[0]
    prediction, profile = predict_scene(
        trained["rf"].model, scene, tiny_config, model_name="rf"
    )
    output = tmp_path / "prediction.tif"
    write_prediction_raster(prediction, profile, output)

    with rasterio.open(output) as src:
        assert src.crs is not None
        assert src.dtypes[0] == "uint8"
        assert src.nodata == PREDICTION_NODATA
        assert src.transform != rasterio.Affine.identity()
        assert set(np.unique(src.read(1))).issubset({1, 2, 3, 4, 5, 255})
        assert src.colormap(1)[1] == (31, 119, 180, 255)

    checks = verify_georeferencing(output, next(iter(scene.asset_hrefs.values())))
    assert checks["bounds_match"] is True


def test_geojson_areas_match_scene_area(
    tiny_config: PipelineConfig, trained: dict, tmp_path
) -> None:
    """Dissolved class polygons cover the valid raster area within 1%."""

    scene = search_local(tiny_config.archive_dir, tiny_config)[0]
    prediction, profile = predict_scene(
        trained["rf"].model, scene, tiny_config, model_name="rf"
    )
    raster_path = tmp_path / "prediction.tif"
    write_prediction_raster(prediction, profile, raster_path)
    geojson_path = tmp_path / "prediction.geojson"
    summary = prediction_to_geojson(raster_path, geojson_path)

    pixel_area = abs(profile["transform"].a * profile["transform"].e)
    valid_pixels = int(np.count_nonzero(prediction != PREDICTION_NODATA))
    expected = valid_pixels * pixel_area
    assert summary["total_area_m2"] > 0
    assert abs(summary["total_area_m2"] - expected) / expected < 0.01
    assert geojson_path.exists()
