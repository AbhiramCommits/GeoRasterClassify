"""Label mapping, block layout and scene choice for the real-data archive."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_real
import make_real_archive as real

from georasterclassify.archive import SceneRef, query_scenes
from georasterclassify.config import PipelineConfig
from georasterclassify.evaluate import compute_metrics

BBOX = (-115.32, 35.99, -114.24, 36.42)


def _scene(scene_id: str, cloud: float) -> SceneRef:
    return SceneRef(scene_id, datetime(2021, 9, 7), (0, 0, 1, 1), cloud, "EPSG:32611", {})


def test_worldcover_codes_map_to_the_class_scheme():
    codes = np.array([[80, 10, 30, 60], [50, 0, 70, 77]], dtype=np.uint8)
    assert real.map_worldcover(codes).tolist() == [[1, 2, 2, 3], [4, 0, 0, 0]]


def test_worldcover_tile_names():
    assert real.worldcover_url(-115.1, 36.2, 2021).endswith("v200_N36W117_Map.tif")
    assert real.worldcover_url(12.0, -0.5, 2020).endswith("2020_v100_S03E012_Map.tif")


def test_blocks_keep_a_gap_and_stay_inside_the_area():
    side = 5120
    blocks = real.block_origins(BBOX, "EPSG:32611", side, side)
    corners = [(left, top) for _, _, left, top in blocks]
    for i, (x, y) in enumerate(corners):
        for other_x, other_y in corners[i + 1 :]:
            assert max(abs(x - other_x), abs(y - other_y)) >= 2 * side
    assert len(blocks) == 36


def test_scene_choice_needs_full_coverage_then_least_cloud():
    whole, part = (0, 0, 100, 100), (0, 0, 100, 45)
    scenes = [(_scene("cloudy", 9), whole), (_scene("clear", 1), whole), (_scene("cut", 0), part)]
    assert real.covering_scene(scenes, (10, 40, 20, 50)).id == "clear"
    assert real.covering_scene(scenes, (90, 90, 110, 95)) is None


def test_newest_processing_version_wins():
    scenes = [_scene(f"S2A_11SPA_20210907_{v}_L2A", 0) for v in (10, 2, 0)]
    assert [s.id for s in real.newest_processing(scenes)] == ["S2A_11SPA_20210907_10_L2A"]


def test_class_edges_mark_both_sides_of_a_boundary():
    labels = np.array([[2, 2, 3, 3]] * 3, dtype=np.uint8)
    assert evaluate_real.class_edges(labels).tolist() == [[False, True, True, False]] * 3


def test_macro_f1_skips_classes_missing_from_the_labels():
    labels = np.array([[1, 2, 3, 4]])
    assert compute_metrics(labels, labels)["macro_f1"] == 1.0


def test_local_archive_reports_its_own_source(tmp_path):
    manifest = {"source_mode": "sentinel2_worldcover2021", "band_order": [], "scenes": []}
    (tmp_path / "scenes.json").write_text(json.dumps(manifest))
    config = PipelineConfig(archive_dir=tmp_path, archive_mode="local")
    assert query_scenes(config).source_mode == "sentinel2_worldcover2021"
