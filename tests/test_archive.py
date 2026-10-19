"""Archive filtering and STAC fallback behaviour (fully offline)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from georasterclassify import archive
from georasterclassify.archive import query_scenes, search_local
from georasterclassify.config import PipelineConfig


def test_local_query_filters_by_bbox_date_and_cloud(
    tiny_config: PipelineConfig,
) -> None:
    """Local filtering honours bbox intersection, inclusive dates, and cloud limit."""

    all_scenes = search_local(tiny_config.archive_dir, tiny_config)
    assert len(all_scenes) == 4

    outside = replace(tiny_config, bbox=(0.0, 0.0, 0.01, 0.01))
    assert search_local(outside.archive_dir, outside) == []

    target = all_scenes[2]
    date_only = replace(
        tiny_config,
        date_start=target.datetime.date().isoformat(),
        date_end=target.datetime.date().isoformat(),
    )
    dated = search_local(tiny_config.archive_dir, date_only)
    assert [scene.id for scene in dated] == [target.id]

    clouds = [scene.cloud_cover for scene in all_scenes]
    threshold = min(clouds)
    cloudy = replace(tiny_config, max_cloud_cover=threshold)
    assert all(scene.cloud_cover <= threshold for scene in search_local(
        tiny_config.archive_dir, cloudy
    ))
    assert len(search_local(tiny_config.archive_dir, cloudy)) >= 1


def test_stac_failure_falls_back_to_local_without_raising(
    tiny_config: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exploding STAC backend must yield a labelled local query instead."""

    def boom(config: PipelineConfig) -> list:
        raise TimeoutError("simulated STAC outage")

    monkeypatch.setattr(archive, "search_stac", boom)
    config = replace(tiny_config, archive_mode="auto")
    result = query_scenes(config, require_labels=True)
    assert result.source_mode == "local_synthetic"
    assert len(result.scenes) >= 1
    assert result.stac_error is not None
    assert "STAC" in (result.fallback_reason or "")
    assert all(scene.label_href for scene in result.scenes)


def test_labelled_requirement_rejects_unlabelled_stac(
    tiny_config: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """STAC scenes without labels trigger the documented labelled fallback."""

    unlabelled = search_local(tiny_config.archive_dir, tiny_config)[0]
    unlabelled = replace(unlabelled, label_href=None, source="stac")
    monkeypatch.setattr(archive, "search_stac", lambda config: [unlabelled])
    config = replace(tiny_config, archive_mode="auto")
    result = query_scenes(config, require_labels=True)
    assert result.source_mode == "local_synthetic"
    assert "no land-surface labels" in (result.fallback_reason or "")
