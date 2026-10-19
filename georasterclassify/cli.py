"""Command-line interface for GeoRasterClassify."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from georasterclassify.archive import query_scenes, scene_shape
from georasterclassify.config import PipelineConfig
from georasterclassify.preprocess import make_datasets
from georasterclassify.train import train_models

LOGGER = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    """JSON encoder for datetimes and paths."""

    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write indented JSON, creating the parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    """Load and validate config, then create output directories."""

    config = PipelineConfig.from_yaml(args.config)
    config.ensure_dirs()
    return config


def command_query(args: argparse.Namespace) -> int:
    """Query the archive and write a scene inventory report."""

    config = _load_config(args)
    result = query_scenes(config)
    rows: list[dict[str, Any]] = []
    header = f"{'id':<28} {'date':<12} {'cloud %':>7} {'crs':<12} {'shape':>12} {'source':<8}"
    print(header)
    print("-" * len(header))
    for scene in result.scenes:
        shape = scene_shape(scene)
        shape_text = f"{shape[0]}x{shape[1]}" if shape else "n/a"
        rows.append(
            {
                **scene.as_dict(),
                "shape": list(shape[:2]) if shape else None,
            }
        )
        print(
            f"{scene.id[:28]:<28} {scene.datetime.date().isoformat():<12} "
            f"{scene.cloud_cover:>7.2f} {str(scene.crs):<12} {shape_text:>12} {scene.source:<8}"
        )
    if not result.scenes:
        print("No scenes matched the configured filters.")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_mode": result.source_mode,
        "fallback_reason": result.fallback_reason,
        "stac_error": result.stac_error,
        "n_scenes": len(result.scenes),
        "config": {
            "bbox": list(config.bbox),
            "date_start": config.date_start,
            "date_end": config.date_end,
            "max_cloud_cover": config.max_cloud_cover,
            "target_crs": config.target_crs,
            "bands": config.bands,
        },
        "scenes": rows,
    }
    _write_json(config.out_dir / "query_report.json", report)
    print(f"\nsource_mode={result.source_mode}  scenes={len(result.scenes)}")
    print(f"wrote {config.out_dir / 'query_report.json'}")
    return 0 if result.scenes else 1


def command_prep(args: argparse.Namespace) -> int:
    """Query labelled scenes, build features, and cache scene-disjoint tile splits."""

    config = _load_config(args)
    result = query_scenes(config, require_labels=True)
    if not result.scenes:
        print("No labelled scenes matched; run scripts/make_synthetic_archive.py first.")
        return 1
    if result.fallback_reason:
        print(f"note: {result.fallback_reason}")
    stats = make_datasets(
        result.scenes,
        config,
        source_mode=result.source_mode,
        fallback_reason=result.fallback_reason,
    )
    shape = stats["feature_stack_shape"]
    print(f"feature stack: {tuple(shape)} ({stats['n_features']} features per pixel)")
    for split_name, split in stats["splits"].items():
        counts = split["class_pixel_counts"]
        count_text = ", ".join(f"{name}={counts[name]}" for name in counts)
        print(
            f"{split_name:<5} {split['n_tiles']:>4} tiles from {len(split['scenes'])} scenes "
            f"[{count_text}]"
        )
    print(f"source_mode={stats['source_mode']}")
    print(f"wrote {config.cache_dir}/{{train,val,test}}.npz and outputs/dataset_stats.json")
    return 0


def command_train(args: argparse.Namespace) -> int:
    """Train the requested model(s) and log wall-clock time and capacity."""

    config = _load_config(args)
    try:
        log = train_models(config, args.model)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    print(f"trained: {', '.join(sorted(log['models']))}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse command tree."""

    parser = argparse.ArgumentParser(prog="georasterclassify", description=__doc__)
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query", help="query the archive and list scenes")
    query.add_argument("--config", default="configs/default.yaml")
    query.set_defaults(func=command_query)

    prep = subparsers.add_parser("prep", help="build feature stacks and tile caches")
    prep.add_argument("--config", default="configs/default.yaml")
    prep.set_defaults(func=command_prep)

    train = subparsers.add_parser("train", help="train Random Forest and/or CNN")
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--model", choices=["rf", "cnn", "both"], default="both")
    train.set_defaults(func=command_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point used by ``python -m georasterclassify.cli``."""

    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
